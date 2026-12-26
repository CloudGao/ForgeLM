#pragma once

#include "duckdb/common/types.hpp"

namespace duckdb {

struct DuckLakeFileType {
	static const LogicalType &Type() {
		static const auto file = LogicalType(LogicalType::UUID).WithAlias("FILE");
		return file;
	}

	static bool IsFile(const LogicalType &type) {
		return type.id() == LogicalTypeId::UUID && type.HasAlias() && type.GetAlias() == "FILE";
	}
};

} // namespace duckdb
