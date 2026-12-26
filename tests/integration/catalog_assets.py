"""Integration fixtures using the same two public actions as the catalog UI."""


def register_and_bind(client, project_id, path, **kwargs):
    response = client.post("/api/catalog/" + path, **kwargs)
    if response.status_code != 201:
        return response
    item = response.json()
    kind = {
        "datasets": "dataset_version",
        "mixtures": "mixture_version",
        "supervision-datasets": "supervision_dataset_version",
        "supervision-mixtures": "supervision_mixture_version",
        "evaluation-datasets": "eval_dataset_version",
    }[path.split("/")[0]]
    bound = client.post(
        f"/api/projects/{project_id}/data-bindings",
        json={
            "asset_type": kind,
            "asset_version_id": item.get("current_version_id") or item["id"],
            "purpose": "evaluation" if kind == "eval_dataset_version" else "training",
        },
    )
    assert bound.status_code == 201, bound.text
    return response
