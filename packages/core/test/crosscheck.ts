/**
 * Cross-language consensus check.
 *
 *   python packages/pytorch/alphaai_pytorch/tools/crosscheck.py write data.json
 *   node packages/core/test/crosscheck.ts data.json
 *
 * Reads the tensors Python wrote, rebuilds them here and compares the canonical
 * hashes. If they differ, a Python-trained pseudogradient would never reach
 * consensus with the TypeScript coordinator.
 */
import fsp from "node:fs/promises";
import { deserializeFloat } from "../src/params.ts";
import { paramsHash } from "../src/params.ts";

const file = process.argv[2];
if (!file) {
  console.error("usage: node packages/core/test/crosscheck.ts <data.json>");
  process.exit(2);
}

const document = JSON.parse(await fsp.readFile(file, "utf8")) as {
  format: "fp32";
  version: number;
  numel: number;
  tensors: Array<{ name: string; shape: number[]; offset: number; bytes: number }>;
  payload: string;
  hash: string;
};

const params = deserializeFloat({
  format: "fp32",
  version: document.version,
  numel: document.numel,
  tensors: document.tensors,
  payload: Buffer.from(document.payload, "base64"),
});

const ours = paramsHash(params);
const same = ours === document.hash;
console.log(JSON.stringify({ pythonHash: document.hash, nodeHash: ours, same }));
if (!same) {
  console.error("canonical hashes disagree: a Python peer would never converge");
  process.exit(1);
}
