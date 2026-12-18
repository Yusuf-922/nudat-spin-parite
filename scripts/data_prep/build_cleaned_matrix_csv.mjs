import fs from "node:fs/promises";

const sourcePath = "makine-ogrenmesi/anne-sagligi-riski/results/distance_dependency_matrix_reduced.csv";
const outputPath = "makine-ogrenmesi/anne-sagligi-riski/results/distance_dependency_matrix_cleaned.csv";

function parseCsvLine(line) {
  const cells = [];
  let value = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        value += '"';
        i += 1;
      } else inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      cells.push(value);
      value = "";
    } else value += ch;
  }
  cells.push(value);
  return cells;
}

function csvCell(value) {
  return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
}

const source = await fs.readFile(sourcePath, "utf8");
const rows = source.trimEnd().split(/\r?\n/).map(parseCsvLine);
const headers = rows[0];
const dataRows = rows.slice(1);
const retainedIndexes = headers
  .map((_, column) => column)
  .filter((column) => dataRows.some((row) => row[column] !== "-" && row[column] !== "--"));
const cleanedRows = rows.map((row) => retainedIndexes.map((column) => csvCell(row[column])).join(","));

await fs.writeFile(outputPath, `${cleanedRows.join("\r\n")}\r\n`, "utf8");
console.log(JSON.stringify({ outputPath, sourceColumns: headers.length, retainedColumns: retainedIndexes.length }));
