/**
 * AlphaAI's public API.
 *
 *   import { Daemon } from "@p2p-aai/core";
 *
 * The CLI and the desktop shell use the daemon; the tests use the lower-level
 * modules directly (protocol, compression, params, coordinator, peer).
 */
export { Daemon } from "./daemon.ts";
export type { DaemonOptions, DaemonStatus, CreateRunOptions, JoinRunOptions } from "./daemon.ts";

export { Coordinator } from "./coordinator.ts";
export { PeerClient } from "./peer.ts";
export type { PeerOptions, JoinTarget } from "./peer.ts";

export {
  DEFAULT_CONFIG,
  DEFAULT_NODE,
  DEFAULT_RUN,
  DEFAULT_VERIFICATION,
  applyEnv,
  configFile,
  deepMerge,
  loadConfig,
  loadConfigSafe,
  parseBandwidth,
  mergeRunConfig,
  saveConfig,
  validateConfig,
} from "./config.ts";
export type { Config, NodeConfig, RunConfig, VerificationConfig } from "./config.ts";

export {
  Identity,
  TrustStore,
  checkPin,
  createInvite,
  deriveSessionKeys,
  edPublicKey,
  hkdf,
  identityPath,
  loadIdentity,
  parseInvite,
  powSolve,
  powVerify,
  verifyInvite,
  verifySignature,
  x25519Ephemeral,
  x25519Shared,
  x25519WithRaw,
} from "./crypto.ts";
export type { IdentityFile, Invite, PinSet, SessionKeys, TrustEntry, TrustFile } from "./crypto.ts";

export {
  FrameReader,
  ProtocolError,
  SecureChannel,
  VERSION,
  MAX_FRAME,
  decodeBlobBody,
  decodeJsonBody,
  decodeUnsealedJson,
  encodeBlobBody,
  encodeFrame,
  encodeUnsealedJson,
  handshakeTranscript,
} from "./protocol.ts";
export type { FrameKind, JsonMessage, ParsedFrame } from "./protocol.ts";

export { connect, Connection, PeerServer } from "./net.ts";
export type { ConnectOptions, PeerInfo, ServerOptions, Purpose, ConnectionHandlers } from "./net.ts";

export {
  addInPlace,
  addScaled,
  assertParamsMatchSpec,
  assertSameSpec,
  cloneParams,
  cosine,
  dequantizeTensor,
  describeParams,
  deserializeFloat,
  deserializeQuantized,
  dot,
  l2norm,
  maxAbs,
  numel,
  paramsHash,
  pseudogradient,
  quantizeTensor,
  serializeFloat,
  serializeQuantized,
  specHash,
  specNumel,
  specOf,
  tensorScale,
  tensorSize,
  weightedMean,
  zerosLike,
} from "./params.ts";
export type {
  FloatSnapshot,
  ModelSpec,
  ParamTensor,
  Params,
  QuantizedParams,
  QuantizedTensor,
  Shape,
  TensorSpec,
} from "./params.ts";

export {
  SPARSE_FORMAT,
  applyErrorFeedback,
  decodeSparse,
  denseOf,
  encodeSparse,
  sparsify,
  sparsifyTensor,
  updateResidual,
} from "./compression.ts";
export type { SparseDelta, SparseTensor } from "./compression.ts";

export { Corpus, BatchSampler, SAMPLE_CORPUS, shardRanges } from "./dataset.ts";
export type { Batch, ShardRange, SamplerOptions } from "./dataset.ts";

export {
  InnerTrainer,
  applyOuterDelta,
  boundsOf,
  encodeFloats,
  evaluate,
  spotCheckGradient,
} from "./trainer.ts";
export type { InnerRoundResult, RoundStats, TrainerState, TrainerOptions } from "./trainer.ts";

export {
  OuterOptimizer,
  aggregate,
} from "./aggregation.ts";
export type { AggregateOptions, AggregateResult, CandidateUpdate } from "./aggregation.ts";

export {
  createReferenceModel,
  initReference,
  referenceLoss,
  referenceLossAndGrad,
  referenceSpec,
  REFERENCE_ARCH,
  tinyReferenceConfig,
} from "./reference-model.ts";
export type { ReferenceConfig, TrainableModel, LossAndGrad } from "./reference-model.ts";

export {
  CHECKPOINT_FORMAT,
  DEFAULT_SHARD_BYTES,
  CheckpointStore,
  assembleFromShards,
  checkpointBytes,
  shardMerkleRoot,
  signManifest,
  verifyManifest,
} from "./checkpoint.ts";
export type { CheckpointManifest, CheckpointManifestBody, CheckpointShard } from "./checkpoint.ts";

export {
  BAN_STRIKES,
  ReputationBook,
} from "./reputation.ts";
export type { ReputationEntry, ReputationFile } from "./reputation.ts";

export {
  challengeSeed,
  compareSpotCheck,
  pickAudits,
  shouldSpotCheck,
} from "./verification.ts";
export type { SpotCheckReport, SpotCheckVerdict } from "./verification.ts";

export {
  BandwidthLimiter,
  decideSchedule,
  detectCaps,
} from "./scheduler.ts";
export type { HostCaps, ScheduleDecision } from "./scheduler.ts";

export { Telemetry } from "./telemetry.ts";
export type {
  LedgerEntry,
  PeerSummary,
  RoundSummary,
  TelemetryEvent,
  TelemetrySnapshot,
} from "./telemetry.ts";

export { PeerStore, RunStore, peersDir, runsDir } from "./store.ts";
export type { CreateRunInput, PeerState } from "./store.ts";

export { startUiServer } from "./server.ts";
export type { UiHandle, UiOptions, UiSource } from "./server.ts";

export { WorkerBridge } from "./bridge.ts";
export type { BridgeOptions, WorkerEvent } from "./bridge.ts";

export {
  Logger,
  Rng,
  formatBytes,
  formatDuration,
  median,
  nowMs,
  parseSize,
  sha256hex,
  sleep,
  alphaaiHome,
} from "./util.ts";
export type { LogLevel } from "./util.ts";
