// VP MODA source front-end: comments, preprocessor, lexer.
#pragma once
#include "common.h"
#include <string>
#include <vector>

// Preprocess a .cu file into plain C-like source. System includes are skipped
// (CUDA builtin types are provided natively by VP MODA), quoted includes are
// inlined relative to the includer / include dirs.
std::string preprocessFile(const std::string& path,
                           int arch,
                           const std::vector<std::string>& includeDirs,
                           const std::vector<std::string>& defines);

// Lex plain source into tokens.
std::vector<Token> lexSource(const std::string& src, const std::string& file);

// Helpers shared with the preprocessor.
std::string stripComments(const std::string& src);