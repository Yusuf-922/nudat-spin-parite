import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const sourcePath = "makine-ogrenmesi/anne-sagligi-riski/results/distance_dependency_matrix_reduced.csv";
const outputPath = "makine-ogrenmesi/anne-sagligi-riski/results/distance_dependency_matrix_cleaned.xlsx";

function parseCsvLine(line) {
  const out = [];
  let value = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        value += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      out.push(value);
      value = "";
    } else {
      value += ch;
    }
  }
  out.push(value);
  return out;
}

const csv = await fs.readFile(sourcePath, "utf8");
const rows = csv.trimEnd().split(/\r?\n/).map(parseCsvLine);
const headers = rows[0];
const dataRows = rows.slice(1);
const retainedIndexes = headers
  .map((_, col) => col)
  .filter((col) => dataRows.some((row) => row[col] !== "-" && row[col] !== "--"));

const values = [headers, ...dataRows]
  .map((row, rowIndex) => retainedIndexes.map((col) => {
    const value = row[col];
    if (rowIndex === 0 || value === "-" || value === "--") return value;
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : value;
  }));

const workbook = Workbook.create();
const sheet = workbook.worksheets.add("İndirgenmiş matris");
sheet.showGridLines = false;
sheet.getRangeByIndexes(0, 0, values.length, values[0].length).values = values;
sheet.getRangeByIndexes(0, 0, 1, values[0].length).format = {
  fill: "#1F4E78",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
sheet.getRangeByIndexes(1, 0, values.length - 1, 1).format = {
  font: { name: "Arial", size: 10, bold: true },
};
sheet.getRangeByIndexes(1, 1, values.length - 1, values[0].length - 1).format.numberFormat = "0.0000";
sheet.getRangeByIndexes(0, 0, values.length, values[0].length).format.verticalAlignment = "center";
sheet.getRangeByIndexes(0, 0, values.length, values[0].length).format.autofitColumns();
sheet.getRangeByIndexes(0, 0, 1, values[0].length).format.rowHeight = 42;
sheet.freezePanes.freezeRows(1);
sheet.freezePanes.freezeColumns(1);
sheet.tabColor = "#1F4E78";

workbook.recalculate();
const check = await workbook.inspect({
  kind: "table",
  range: "A1:H8",
  include: "values,formulas",
  tableMaxRows: 8,
  tableMaxCols: 8,
});
console.log(check.ndjson);
const preview = await workbook.render({ sheetName: "İndirgenmiş matris", range: "A1:H8", scale: 1, format: "png" });
await fs.writeFile("matrix_cleaned_preview.png", new Uint8Array(await preview.arrayBuffer()));
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(JSON.stringify({ outputPath, sourceColumns: headers.length, retainedColumns: retainedIndexes.length, removedColumns: headers.length - retainedIndexes.length }));
