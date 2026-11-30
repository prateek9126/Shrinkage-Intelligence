/**
 * Pure JSON File Persistence Layer (No Database).
 * Reads and writes structured analytical datasets and model outputs as JSON files in /data.
 */

const fs = require("fs");
const path = require("path");
const { DATA_DIR } = require("./config");

function ensureDataDir() {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
}

function existsJson(filePath) {
  return fs.existsSync(filePath);
}

function readJson(filePath) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`JSON data file not found: ${filePath}`);
  }
  const raw = fs.readFileSync(filePath, "utf8");
  return JSON.parse(raw);
}

function writeJson(filePath, data, pretty = false) {
  ensureDataDir();
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  const payload = pretty ? JSON.stringify(data, null, 2) : JSON.stringify(data);
  fs.writeFileSync(filePath, payload, "utf8");
  return filePath;
}

/**
 * Stream-write large JSON arrays in chunks to minimize V8 string concatenation memory.
 */
function writeJsonArrayStream(filePath, records) {
  ensureDataDir();
  return new Promise((resolve, reject) => {
    const stream = fs.createWriteStream(filePath, { encoding: "utf8" });
    stream.on("error", reject);
    stream.on("finish", () => resolve(filePath));

    stream.write("[\n");
    const chunkSize = 2000;
    for (let i = 0; i < records.length; i += chunkSize) {
      const end = Math.min(i + chunkSize, records.length);
      let chunk = "";
      for (let j = i; j < end; j++) {
        chunk += JSON.stringify(records[j]);
        if (j < records.length - 1) chunk += ",\n";
      }
      stream.write(chunk);
    }
    stream.write("\n]");
    stream.end();
  });
}

module.exports = {
  ensureDataDir,
  existsJson,
  readJson,
  writeJson,
  writeJsonArrayStream,
};
