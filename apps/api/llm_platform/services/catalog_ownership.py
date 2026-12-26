"""Keep catalog identity independent of the project executing a workflow."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import models as m
from .global_data import ensure_global_data_project, is_global_data_project


def bind_output(session: Session, project_id: str, kind: str, version_id: str) -> None:
    if is_global_data_project(session.get(m.Project, project_id)):
        return
    purpose = "evaluation" if kind == "eval_dataset_version" else "training"
    if session.scalar(
        select(m.ProjectDataBinding.id).filter_by(
            project_id=project_id, asset_type=kind, asset_version_id=version_id, purpose=purpose
        )
    ):
        return
    from ..routers.catalog import create_project_data_binding
    from ..schemas import ProjectDataBindingCreate
    from .transactions import domain_transaction

    with domain_transaction(session):
        create_project_data_binding(
            project_id,
            ProjectDataBindingCreate(asset_type=kind, asset_version_id=version_id, purpose=purpose),
            session,
        )


def available_name(name: str, project_id: str, taken: set[str]) -> str:
    candidate = name
    n = 0
    while candidate in taken:
        n += 1
        suffix = f" · {project_id[:8]}" + (f"-{n}" if n > 1 else "")
        candidate = name[: 180 - len(suffix)] + suffix
    taken.add(candidate)
    return candidate


def consolidate_catalog(session: Session) -> None:
    """Run inside the startup transaction before the scheduler accepts work."""
    owner = ensure_global_data_project(session).id
    for model, column, kind in (
        (m.Dataset, m.DatasetVersion.dataset_id, "dataset_version"),
        (m.DataMixture, m.DataMixtureVersion.mixture_id, "mixture_version"),
        (
            m.SupervisionDataset,
            m.SupervisionDatasetVersion.supervision_dataset_id,
            "supervision_dataset_version",
        ),
        (
            m.SupervisionMixture,
            m.SupervisionMixtureVersion.mixture_id,
            "supervision_mixture_version",
        ),
        (m.EvalDatasetVersion, None, "eval_dataset_version"),
    ):
        rows = session.scalars(
            select(model).where(model.project_id != owner).order_by(model.created_at, model.id)
        ).all()
        if not rows:
            continue
        taken = set(session.scalars(select(model.name).where(model.project_id == owner)))
        names = {}
        for row in rows:
            old, name = row.project_id, row.name
            versions = (
                [row.id]
                if column is None
                else list(session.scalars(select(column.class_.id).where(column == row.id)))
            )
            for version_id in versions:
                bind_output(session, old, kind, version_id)
            if (old, name) not in names:
                names[old, name] = available_name(name, old, taken)
            row.name = names[old, name]
            row.project_id = owner
            session.add(
                m.AuditEvent(
                    project_id=owner,
                    action="catalog.transfer",
                    subject_type=model.__tablename__,
                    subject_id=row.id,
                    payload={
                        "previous_project_id": old,
                        "previous_name": name,
                        "name": row.name,
                        "version_ids": versions,
                    },
                )
            )
        session.flush()
