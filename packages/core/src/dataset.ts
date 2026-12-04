/**
 * Corpus loading, byte-range sharding and deterministic batch sampling.
 *
 * The coordinator assigns every peer a byte range of the corpus. Peers only read
 * their own range: the data never leaves the machine that holds it. Shard
 * boundaries are aligned to UTF-8 code points so a peer never decodes a partial
 * character, and batches are seeded from data every peer already knows (round,
 * seed, peer index) so a spot-check can be reproduced.
 */
import fsp from "node:fs/promises";
import path from "node:path";
import { Rng, sha256hex } from "./util.ts";

export interface ShardRange {
  index: number;
  count: number;
  start: number;
  end: number;
}

export interface Batch {
  /** Context windows: each row is `contextLength` token ids. */
  inputs: number[][];
  /** The next token after each window. */
  targets: number[];
}

const isContinuation = (byte: number): boolean => (byte & 0xc0) === 0x80;

/**
 * The byte ranges for `count` peers over `total` bytes. Ranges partition the
 * file exactly: the last end equals the total.
 */
export function shardRanges(total: number, count: number): ShardRange[] {
  const n = Math.max(1, count);
  const ranges: ShardRange[] = [];
  for (let index = 0; index < n; index += 1) {
    ranges.push({
      index,
      count: n,
      start: Math.floor((total * index) / n),
      end: Math.floor((total * (index + 1)) / n),
    });
  }
  return ranges;
}

export class Corpus {
  readonly file: string;
  readonly bytes: Buffer;
  readonly sha256: string;
  #vocab: Map<string, number> | null = null;
  #chars: string[] | null = null;

  private constructor(file: string, bytes: Buffer) {
    this.file = file;
    this.bytes = bytes;
    this.sha256 = sha256hex(bytes);
  }

  static async load(file: string): Promise<Corpus> {
    const resolved = path.resolve(file);
    const bytes = await fsp.readFile(resolved);
    if (bytes.length === 0) throw new Error(`corpus ${resolved} is empty`);
    return new Corpus(resolved, bytes);
  }

  /** Build an in-memory corpus (tests, demos and the reference run). */
  static fromText(text: string, name = "<memory>"): Corpus {
    if (text.length === 0) throw new Error("corpus text is empty");
    return new Corpus(name, Buffer.from(text, "utf8"));
  }

  get length(): number {
    return this.bytes.length;
  }

  /** The shared vocabulary: every distinct code point, sorted. Pinned per run. */
  get chars(): string[] {
    if (this.#chars === null) {
      const set = new Set<string>();
      for (const char of this.text()) set.add(char);
      this.#chars = [...set].sort();
    }
    return this.#chars;
  }

  get vocab(): Map<string, number> {
    if (this.#vocab === null) {
      this.#vocab = new Map(this.chars.map((char, index) => [char, index]));
    }
    return this.#vocab;
  }

  get vocabSize(): number {
    return this.chars.length;
  }

  /** The whole file as text — only used to build the pinned vocabulary. */
  text(): string {
    return this.bytes.toString("utf8");
  }

  shard(index: number, count: number): ShardRange {
    const ranges = shardRanges(this.bytes.length, count);
    const range = ranges[Math.min(Math.max(index, 0), ranges.length - 1)];
    return range as ShardRange;
  }

  /**
   * The peer's own slice as text. Start advances past a partial code point; end
   * retreats to the last complete code point. Never reads outside the range.
   */
  shardText(range: ShardRange): string {
    let start = Math.min(Math.max(range.start, 0), this.bytes.length);
    let end = Math.min(Math.max(range.end, start), this.bytes.length);

    while (start < end && isContinuation(this.bytes[start] as number)) start += 1;
    while (end > start && end < this.bytes.length && isContinuation(this.bytes[end] as number)) {
      end -= 1;
    }

    return this.bytes.subarray(start, end).toString("utf8");
  }

  /** Token ids for a shard, in the pinned vocabulary. */
  tokenIds(range: ShardRange): number[] {
    const vocab = this.vocab;
    const text = this.shardText(range);
    const tokens: number[] = [];
    for (const char of text) {
      const id = vocab.get(char);
      if (id !== undefined) tokens.push(id);
    }
    return tokens;
  }
}

export interface SamplerOptions {
  contextLength: number;
  batchSize: number;
}

/**
 * Deterministic batches from a token stream: the generator is reseeded at the
 * start of every round with `seed|round|peerIndex`, so a peer that trains twice
 * on the same round (a spot-check) sees exactly the same batches.
 */
export class BatchSampler {
  #tokens: number[];
  #options: SamplerOptions;

  constructor(tokens: number[], options: SamplerOptions) {
    this.#tokens = tokens;
    this.#options = options;
  }

  get tokenCount(): number {
    return this.#tokens.length;
  }

  /** The sampled batches for one round. */
  batches(seed: string, round: number, peerIndex: number, steps: number): Batch[] {
    const { contextLength, batchSize } = this.#options;
    const window = contextLength + 1;
    if (this.#tokens.length < window) {
      throw new Error(
        `shard has ${this.#tokens.length} tokens; a batch window needs ${window}`,
      );
    }

    const rng = new Rng(`${seed}|${round}|${peerIndex}`);
    const maxStart = this.#tokens.length - window;
    const batches: Batch[] = [];
    const size = Math.max(1, Math.min(batchSize, 1024));

    for (let step = 0; step < steps; step += 1) {
      const inputs: number[][] = [];
      const targets: number[] = [];
      for (let item = 0; item < size; item += 1) {
        const at = rng.int(maxStart + 1);
        inputs.push(this.#tokens.slice(at, at + contextLength));
        targets.push(this.#tokens[at + contextLength] as number);
      }
      batches.push({ inputs, targets });
    }
    return batches;
  }

  /** The fixed batch used for a spot-check challenge: deterministic by design. */
  challengeBatch(challengeSeed: string, contextLength: number, item: number): Batch {
    const window = contextLength + 1;
    const rng = new Rng(challengeSeed);
    const at = rng.int(Math.max(1, this.#tokens.length - window));
    return {
      inputs: [this.#tokens.slice(at, at + contextLength)],
      targets: [this.#tokens[at + contextLength] as number],
    };
  }
}

/** A tiny built-in corpus for is-a-it-works demos and the integration test. */
export const SAMPLE_CORPUS = `alphaai weaves idle machines into one training run.
a peer trains on its own shard and keeps the model local.
once per round the swarm exchanges a sparse int8 pseudogradient.
the coordinator averages the updates and takes the outer step.
every round ends with a canonical hash of the parameters.
a peer that drifts resyncs instead of diverging silently.
data never leaves the machine that holds the shard.
an update is bounded and checked before it enters the mean.
reputation strikes and random spot-checks make lying costly.
elastic membership lets a slow machine rejoin the next round.
`;
