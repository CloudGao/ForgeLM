#include "common/ducklake_file_type.hpp"
#include "duckdb/common/type_visitor.hpp"
#include "storage/ducklake_object_manager.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_transaction.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "storage/ducklake_scan.hpp"
#include "duckdb/catalog/catalog_entry/copy_function_catalog_entry.hpp"
#include "duckdb/execution/operator/persistent/physical_copy_to_file.hpp"

namespace duckdb {
namespace {
// Only the active vector-sized hash table is outside the buffer manager.
struct ReferenceBuffer {
	explicit ReferenceBuffer(ClientContext &context) : ctx(context) {
	}
	ClientContext &ctx;
	unordered_map<hugeint_t, int64_t> entries;
	unique_ptr<ColumnDataCollection> rows;
	void Flush() {
		if (entries.empty()) {
			return;
		}
		if (!rows) {
			rows = make_uniq<ColumnDataCollection>(ctx, vector<LogicalType> {LogicalType::UUID, LogicalType::BIGINT});
		}
		DataChunk chunk;
		chunk.Initialize(ctx, rows->Types());
		auto versions = FlatVector::GetDataMutable<hugeint_t>(chunk.data[0]);
		auto counts = FlatVector::GetDataMutable<int64_t>(chunk.data[1]);
		idx_t i = 0;
		for (auto &item : entries) {
			versions[i] = item.first;
			counts[i++] = item.second;
		}
		chunk.SetCardinality(i);
		rows->Append(chunk);
		entries.clear();
	}
};
void AddCount(ReferenceBuffer &buffer, hugeint_t version) {
	if (buffer.entries.size() == STANDARD_VECTOR_SIZE) {
		buffer.Flush();
	}
	buffer.entries[version]++;
}

bool ContainsFile(const LogicalType &type) {
	return DuckLakeFileType::IsFile(type) || (type.IsNested() && TypeVisitor::Contains(type, DuckLakeFileType::IsFile));
}

// Follow parent validity and list offsets without materializing text or other payloads.
void CountNested(const RecursiveUnifiedVectorFormat &column, idx_t row, ReferenceBuffer &source) {
	auto &data = column.unified;
	auto index = data.sel->get_index(row);
	if (!data.validity.RowIsValid(index)) {
		return;
	}
	switch (column.logical_type.id()) {
	case LogicalTypeId::UUID:
		if (DuckLakeFileType::IsFile(column.logical_type)) {
			AddCount(source, data.GetData<hugeint_t>()[index]);
		}
		return;
	case LogicalTypeId::STRUCT:
		for (auto &child : column.children) {
			CountNested(child, index, source);
		}
		return;
	case LogicalTypeId::LIST:
	case LogicalTypeId::MAP: {
		auto entry = data.GetData<list_entry_t>()[index];
		for (idx_t i = 0; i < entry.length; i++) {
			CountNested(column.children[0], entry.offset + i, source);
		}
		return;
	}
	default:
		if (ContainsFile(column.logical_type)) {
			throw NotImplementedException("Unsupported managed FILE container");
		}
	}
}

// A single pass handles flat, dictionary and constant references.
void CountFiles(Vector &column, idx_t size, ReferenceBuffer &counts) {
	UnifiedVectorFormat input;
	column.ToUnifiedFormat(input);
	auto versions = UnifiedVectorFormat::GetData<hugeint_t>(input);
	for (idx_t row = 0; row < size; row++) {
		auto index = input.sel->get_index(row);
		if (input.validity.RowIsValid(index)) {
			AddCount(counts, versions[index]);
		}
	}
}

struct ObjectCopyInfo : CopyFunctionInfo {
	ObjectCopyInfo(DuckLakeCatalog &lake, const vector<LogicalType> &types_p) : catalog(lake), types(types_p) {
	}
	DuckLakeCatalog &catalog;
	vector<LogicalType> types;
};
struct ObjectWriter : GlobalFunctionData {
	ObjectWriter(ClientContext &ctx, FunctionData &bind, const string &name)
	    : path(name), base(DuckLakeFunctions::GetCopyFunction(ctx, "parquet").function),
	      inner(base.copy_to_initialize_global(ctx, bind, name)) {
	}
	string path;
	CopyFunction base;
	unique_ptr<GlobalFunctionData> inner;
	optional_ptr<const ObjectCopyInfo> info;
	mutex lock;
	unique_ptr<ColumnDataCollection> counts;
};
struct ObjectBatch : PreparedBatchData {
	unique_ptr<PreparedBatchData> inner;
	unique_ptr<ColumnDataCollection> counts;
};
} // namespace
bool DuckLakeObjectManager::ContainsFiles(const vector<LogicalType> &types) {
	for (auto &type : types) {
		if (ContainsFile(type)) {
			return true;
		}
	}
	return false;
}

void DuckLakeObjectManager::Wrap(CopyFunction &f, DuckLakeCatalog &catalog, const vector<LogicalType> &types) {
	if (!f.prepare_batch || !f.flush_batch) {
		throw NotImplementedException("Managed FILE requires Parquet batch output");
	}
	f.function_info = make_shared_ptr<ObjectCopyInfo>(catalog, types);
	f.execution_mode = [](bool ordered, bool) {
		return ordered ? CopyFunctionExecutionMode::REGULAR_COPY_TO_FILE
		               : CopyFunctionExecutionMode::PARALLEL_COPY_TO_FILE;
	};
	f.copy_to_initialize_global = [](ClientContext &ctx, FunctionData &bind,
	                                 const string &name) -> unique_ptr<GlobalFunctionData> {
		return make_uniq<ObjectWriter>(ctx, bind, name);
	};
	f.initialize_operator = [](GlobalFunctionData &state, const PhysicalOperator &op) {
		auto &w = state.Cast<ObjectWriter>();
		w.info = static_cast<const ObjectCopyInfo *>(
		    static_cast<const PhysicalCopyToFile &>(op).function.function_info.get());
		if (w.base.initialize_operator) {
			w.base.initialize_operator(*w.inner, op);
		}
	};
	f.copy_to_get_written_statistics = [](ClientContext &ctx, FunctionData &bind, GlobalFunctionData &state,
	                                      CopyFunctionFileStatistics &stats) {
		auto &w = state.Cast<ObjectWriter>();
		w.base.copy_to_get_written_statistics(ctx, bind, *w.inner, stats);
	};
	f.file_size_bytes = [](GlobalFunctionData &state) {
		auto &w = state.Cast<ObjectWriter>();
		return w.base.file_size_bytes(*w.inner);
	};
	f.prepare_batch = [](ClientContext &ctx, FunctionData &bind, GlobalFunctionData &state,
	                     unique_ptr<ColumnDataCollection> batch) -> unique_ptr<PreparedBatchData> {
		auto &w = state.Cast<ObjectWriter>();
		auto out = make_uniq<ObjectBatch>();
		ReferenceBuffer buffer(ctx);
		for (auto &chunk : batch->Chunks()) {
			for (idx_t col = 0; col < chunk.ColumnCount(); col++) {
				auto &type = w.info->types.at(col);
				if (DuckLakeFileType::IsFile(type)) {
					CountFiles(chunk.data[col], chunk.size(), buffer);
					continue;
				}
				if (!ContainsFile(type)) {
					continue;
				}
				RecursiveUnifiedVectorFormat nested;
				Vector::RecursiveToUnifiedFormat(chunk.data[col], nested);
				for (idx_t row = 0; row < chunk.size(); row++) {
					CountNested(nested, row, buffer);
				}
			}
		}
		buffer.Flush();
		out->counts = std::move(buffer.rows);
		out->inner = w.base.prepare_batch(ctx, bind, *w.inner, std::move(batch));
		return std::move(out);
	};
	// Rotation can select a different output file after batch preparation.
	f.flush_batch = [](ClientContext &ctx, FunctionData &bind, GlobalFunctionData &state, PreparedBatchData &data) {
		auto &w = state.Cast<ObjectWriter>();
		auto &batch = data.Cast<ObjectBatch>();
		w.base.flush_batch(ctx, bind, *w.inner, *batch.inner);
		lock_guard<mutex> guard(w.lock);
		if (!w.counts) {
			w.counts = std::move(batch.counts);
		} else if (batch.counts) {
			w.counts->Combine(*batch.counts);
		}
	};
	f.copy_to_finalize = [](ClientContext &ctx, FunctionData &bind, GlobalFunctionData &state) {
		auto &w = state.Cast<ObjectWriter>();
		w.base.copy_to_finalize(ctx, bind, *w.inner);
		if (!w.counts) {
			return;
		}
		auto &manager = DuckLakeTransaction::Get(ctx, w.info->catalog).Objects();
		lock_guard<mutex> guard(manager.object_lock);
		manager.outputs[w.path].counts = std::move(w.counts);
	};
}

} // namespace duckdb
