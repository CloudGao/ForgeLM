#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/function/combine_types_rule.hpp"
#include "duckdb/common/exception/binder_exception.hpp"
#include "common/ducklake_file_type.hpp"
#include "storage/ducklake_object_manager.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_transaction.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "functions/ducklake_table_functions.hpp"
#include "storage/ducklake_object_storage.hpp"
#include "duckdb/execution/expression_executor_state.hpp"
#include "duckdb/function/scalar_function.hpp"

namespace duckdb {
enum class FileOperation { IMPORT, READ, VERIFY, OBJECT_ID };

template <FileOperation OP>
static void ManagedFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &context = state.GetContext();
	for (idx_t row = 0; row < args.size(); row++) {
		bool missing = false;
		for (idx_t col = 0; col < args.ColumnCount(); col++) {
			if (args.GetValue(col, row).IsNull()) {
				missing = true;
				break;
			}
		}
		if (missing) {
			result.SetValue(row, Value(result.GetType()));
			continue;
		}
		auto &catalog = Catalog::GetCatalog(context, Identifier(args.GetValue(0, row).GetValue<string>()));
		if (catalog.GetCatalogType() != "ducklake") {
			throw InvalidInputException("Managed files require a DuckLake catalog");
		}
		auto &tx = DuckLakeTransaction::Get(context, catalog);
		if (tx.GetCatalog().MetadataCatalogType() != "duckdb" || tx.GetMetadataManager().IsRemote()) {
			throw NotImplementedException("Managed files require DuckDB metadata");
		}
		if (OP == FileOperation::OBJECT_ID && args.data[0].GetVectorType() == VectorType::CONSTANT_VECTOR) {
			tx.Objects().ObjectIds(tx, args.data[1], args.size(), result);
			return;
		}
		auto arg = args.GetValue(1, row);
		if (OP == FileOperation::IMPORT) {
			auto previous = args.ColumnCount() == 3 ? args.GetValue(2, row) : Value();
			result.SetValue(row, tx.Objects().Import(context, tx, arg.GetValue<string>(), previous));
		} else if (OP == FileOperation::OBJECT_ID) {
			Vector single(arg, count_t(1));
			Vector id(LogicalType::UUID, 1);
			tx.Objects().ObjectIds(tx, single, 1, id);
			result.SetValue(row, id.GetValue(0));
		} else if (OP == FileOperation::VERIFY) {
			result.SetValue(row, tx.Objects().Verify(context, tx, arg));
		} else {
			result.SetValue(row, tx.Objects().Read(context, tx, arg, args.GetValue(2, row).GetValue<int64_t>(),
			                                       args.GetValue(3, row).GetValue<int64_t>()));
		}
	}
}

void DuckLakeObjectManager::Register(ExtensionLoader &loader) {
	ducklake_objects::RegisterGC(loader);
	auto file = DuckLakeFileType::Type();
	auto text = LogicalType::VARCHAR;
	loader.RegisterType("file", file);
	loader.RegisterCastFunction(LogicalType::UUID, file, BoundCastInfo(DefaultCasts::ReinterpretCast));
	loader.RegisterCastFunction(file, LogicalType::UUID, BoundCastInfo(DefaultCasts::ReinterpretCast));
	// Aliases otherwise win common-type inference even when implicit casts are disabled.
	loader.RegisterCombineTypesRule(
	    {[](const LogicalType &left, const LogicalType &right) {
		     return DuckLakeFileType::IsFile(left) != DuckLakeFileType::IsFile(right);
	     },
	     [](LogicalTypeResolver &, const LogicalType &left, const LogicalType &right, LogicalType &result) {
		     const bool left_file = DuckLakeFileType::IsFile(left);
		     const auto other = left_file ? right.id() : left.id();
		     if (other != LogicalTypeId::SQLNULL && other != LogicalTypeId::UNKNOWN) {
			     // Returning false still lets forced inference choose an operand for equality and UNION.
			     throw BinderException("Cannot mix values of type %s and %s without an explicit cast", left, right);
		     }
		     result = left_file ? left : right;
		     return true;
	     }});
	loader.RegisterType("content", LogicalType::LIST(LogicalType::STRUCT({{"txt", text}, {"media", file}})));
	ScalarFunction put("ducklake_file_import", {text, text}, file, ManagedFunction<FileOperation::IMPORT>);
	ScalarFunction replace("ducklake_file_replace", {text, text, file}, file, ManagedFunction<FileOperation::IMPORT>);
	ScalarFunction read("ducklake_file_read_range", {text, file, LogicalType::BIGINT, LogicalType::BIGINT},
	                    LogicalType::BLOB, ManagedFunction<FileOperation::READ>);
	ScalarFunction verify("ducklake_file_verify", {text, file}, LogicalType::BOOLEAN,
	                      ManagedFunction<FileOperation::VERIFY>);
	ScalarFunction id("ducklake_file_object_id", {text, file}, LogicalType::UUID,
	                  ManagedFunction<FileOperation::OBJECT_ID>);
	loader.RegisterFunction(
	    ScalarFunction("ducklake_file_version", {file}, LogicalType::UUID,
	                   [](DataChunk &args, ExpressionState &, Vector &result) { result.Reinterpret(args.data[0]); }));
	for (auto function : {&put, &replace, &read, &verify, &id}) {
		function->SetFallible();
		function->SetStability(FunctionStability::VOLATILE);
		loader.RegisterFunction(*function);
	}
}

} // namespace duckdb
