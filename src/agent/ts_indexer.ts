/**
 * Lightweight TypeScript/JavaScript AST symbol extractor using the TypeScript Compiler API.
 * Runs directly on Node >= 22.6 (erasable TypeScript syntax) without a separate build step.
 *
 * Usage:
 *   node src/agent/ts_indexer.ts --repo data/sample_repo [--query promo] [--ext .ts]
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import type tsTypes from "typescript";

export interface IndexedSymbol {
  file: string;
  symbol: string;
  kind: "function" | "component" | "class" | "method" | "interface" | "type" | "enum" | "variable";
  line: number;
  end_line: number;
  exported: boolean;
  signature: string;
}

const SKIP_DIRS = new Set(["node_modules", ".git", "dist", "build", ".next", "coverage"]);
const SUPPORTED_EXTS = new Set([".ts", ".tsx", ".js", ".jsx"]);

function parseArgs(argv: string[]): { repo: string; query: string; ext: string } {
  let repo = "data/sample_repo";
  let query = "";
  let ext = "";

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--repo" && i + 1 < argv.length) {
      repo = argv[i + 1];
      i += 1;
    } else if (arg === "--query" && i + 1 < argv.length) {
      query = argv[i + 1];
      i += 1;
    } else if (arg === "--ext" && i + 1 < argv.length) {
      ext = argv[i + 1];
      i += 1;
    }
  }
  return { repo, query, ext };
}

function loadTypeScriptCompiler(repoRoot: string): typeof tsTypes {
  const candidates = [
    path.join(repoRoot, "package.json"),
    path.join(process.cwd(), "data", "sample_repo", "package.json"),
    path.join(process.cwd(), "package.json"),
  ];
  for (const pkgPath of candidates) {
    if (fs.existsSync(pkgPath)) {
      try {
        const req = createRequire(pkgPath);
        return req("typescript") as typeof tsTypes;
      } catch {
        // Try next candidate
      }
    }
  }
  const fallbackReq = createRequire(import.meta.url);
  return fallbackReq("typescript") as typeof tsTypes;
}

function walkSourceFiles(dir: string, results: string[] = []): string[] {
  if (!fs.existsSync(dir)) {
    return results;
  }
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (SKIP_DIRS.has(entry.name)) {
      continue;
    }
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkSourceFiles(fullPath, results);
    } else if (entry.isFile() && SUPPORTED_EXTS.has(path.extname(entry.name).toLowerCase())) {
      results.push(fullPath);
    }
  }
  return results.sort();
}

function getScriptKind(ts: typeof tsTypes, filePath: string): tsTypes.ScriptKind {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === ".tsx") return ts.ScriptKind.TSX;
  if (ext === ".jsx") return ts.ScriptKind.JSX;
  if (ext === ".js") return ts.ScriptKind.JS;
  return ts.ScriptKind.TS;
}

function hasExportModifier(ts: typeof tsTypes, node: tsTypes.Node): boolean {
  if (!ts.canHaveModifiers(node)) {
    return false;
  }
  const modifiers = ts.getModifiers(node);
  return Boolean(modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword));
}

function getLineSpan(sourceFile: tsTypes.SourceFile, node: tsTypes.Node): { line: number; end_line: number } {
  const start = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile));
  const end = sourceFile.getLineAndCharacterOfPosition(node.getEnd());
  return { line: start.line + 1, end_line: end.line + 1 };
}

function getSignatureSnippet(sourceFile: tsTypes.SourceFile, node: tsTypes.Node): string {
  const raw = node.getText(sourceFile).split(/\r?\n/)[0]?.trim() ?? "";
  return raw.length > 140 ? `${raw.slice(0, 137)}...` : raw;
}

function isReactComponentDecl(
  ts: typeof tsTypes,
  decl: tsTypes.VariableDeclaration,
  relPath: string
): boolean {
  const name = decl.name.getText();
  const isPascal = /^[A-Z][A-Za-z0-9]*$/.test(name);
  const typeText = decl.type?.getText() ?? "";
  if (typeText.includes("React.FC") || typeText.includes("FC<")) {
    return true;
  }
  if (isPascal && (relPath.endsWith(".tsx") || relPath.endsWith(".jsx"))) {
    return Boolean(
      decl.initializer &&
        (ts.isArrowFunction(decl.initializer) || ts.isFunctionExpression(decl.initializer))
    );
  }
  return false;
}

function extractSymbolsFromFile(
  ts: typeof tsTypes,
  repoRoot: string,
  filePath: string
): IndexedSymbol[] {
  const content = fs.readFileSync(filePath, "utf8");
  const relPath = path.relative(repoRoot, filePath).split(path.sep).join("/");
  const sourceFile = ts.createSourceFile(
    filePath,
    content,
    ts.ScriptTarget.ES2022,
    true,
    getScriptKind(ts, filePath)
  );

  const symbols: IndexedSymbol[] = [];

  for (const stmt of sourceFile.statements) {
    const exported = hasExportModifier(ts, stmt);

    if (ts.isFunctionDeclaration(stmt) && stmt.name) {
      const span = getLineSpan(sourceFile, stmt);
      symbols.push({
        file: relPath,
        symbol: stmt.name.text,
        kind: "function",
        line: span.line,
        end_line: span.end_line,
        exported,
        signature: getSignatureSnippet(sourceFile, stmt),
      });
    } else if (ts.isClassDeclaration(stmt) && stmt.name) {
      const span = getLineSpan(sourceFile, stmt);
      const className = stmt.name.text;
      symbols.push({
        file: relPath,
        symbol: className,
        kind: "class",
        line: span.line,
        end_line: span.end_line,
        exported,
        signature: getSignatureSnippet(sourceFile, stmt),
      });
      for (const member of stmt.members) {
        if (ts.isMethodDeclaration(member) && member.name) {
          const mSpan = getLineSpan(sourceFile, member);
          symbols.push({
            file: relPath,
            symbol: `${className}.${member.name.getText(sourceFile)}`,
            kind: "method",
            line: mSpan.line,
            end_line: mSpan.end_line,
            exported,
            signature: getSignatureSnippet(sourceFile, member),
          });
        }
      }
    } else if (ts.isInterfaceDeclaration(stmt)) {
      const span = getLineSpan(sourceFile, stmt);
      symbols.push({
        file: relPath,
        symbol: stmt.name.text,
        kind: "interface",
        line: span.line,
        end_line: span.end_line,
        exported,
        signature: getSignatureSnippet(sourceFile, stmt),
      });
    } else if (ts.isTypeAliasDeclaration(stmt)) {
      const span = getLineSpan(sourceFile, stmt);
      symbols.push({
        file: relPath,
        symbol: stmt.name.text,
        kind: "type",
        line: span.line,
        end_line: span.end_line,
        exported,
        signature: getSignatureSnippet(sourceFile, stmt),
      });
    } else if (ts.isEnumDeclaration(stmt)) {
      const span = getLineSpan(sourceFile, stmt);
      symbols.push({
        file: relPath,
        symbol: stmt.name.text,
        kind: "enum",
        line: span.line,
        end_line: span.end_line,
        exported,
        signature: getSignatureSnippet(sourceFile, stmt),
      });
    } else if (ts.isVariableStatement(stmt)) {
      for (const decl of stmt.declarationList.declarations) {
        if (!ts.isIdentifier(decl.name)) {
          continue;
        }
        const span = getLineSpan(sourceFile, stmt);
        let kind: IndexedSymbol["kind"] = "variable";
        if (isReactComponentDecl(ts, decl, relPath)) {
          kind = "component";
        } else if (
          decl.initializer &&
          (ts.isArrowFunction(decl.initializer) || ts.isFunctionExpression(decl.initializer))
        ) {
          kind = "function";
        }
        symbols.push({
          file: relPath,
          symbol: decl.name.text,
          kind,
          line: span.line,
          end_line: span.end_line,
          exported,
          signature: getSignatureSnippet(sourceFile, stmt),
        });
      }
    }
  }

  return symbols;
}

function normalizeExt(ext: string): string {
  if (!ext) return "";
  const cleaned = ext.trim().toLowerCase();
  return cleaned.startsWith(".") ? cleaned : `.${cleaned}`;
}

function main(): void {
  const { repo, query, ext } = parseArgs(process.argv.slice(2));
  const repoRoot = path.resolve(repo);
  const ts = loadTypeScriptCompiler(repoRoot);

  const searchRoot = fs.existsSync(path.join(repoRoot, "src"))
    ? path.join(repoRoot, "src")
    : repoRoot;
  const files = walkSourceFiles(searchRoot);
  const extFilter = normalizeExt(ext);

  let symbols: IndexedSymbol[] = [];
  for (const filePath of files) {
    if (extFilter && path.extname(filePath).toLowerCase() !== extFilter) {
      continue;
    }
    symbols.push(...extractSymbolsFromFile(ts, repoRoot, filePath));
  }

  if (query.trim()) {
    const terms = query
      .toLowerCase()
      .split(/[\s_/.-]+/)
      .filter(Boolean);
    symbols = symbols.filter((item) => {
      const haystack = `${item.symbol} ${item.file} ${item.kind} ${item.signature}`.toLowerCase();
      return terms.every((t) => haystack.includes(t));
    });
  }

  process.stdout.write(
    JSON.stringify(
      {
        repo: repoRoot,
        files_scanned: files.length,
        count: symbols.length,
        symbols,
      },
      null,
      2
    )
  );
}

main();
