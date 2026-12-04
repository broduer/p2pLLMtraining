/**
 * Internal re-exports used by the algorithm modules.
 *
 * Keeping one import site for infrastructure types avoids import cycles between
 * `params.ts`, `config.ts` and the algorithm files that consume them.
 */
export {
  addInPlace,
  cosine,
  l2norm,
  paramsHash,
  pseudogradient,
  type ModelSpec,
  type ParamTensor,
  type Params,
  type Shape,
  zerosLike,
  cloneParams,
  weightedMean,
} from "./params.ts";
export type { RunConfig, VerificationConfig, NodeConfig, Config } from "./config.ts";
