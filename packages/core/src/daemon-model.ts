/**
 * A stand-in model for the coordinator of a PyTorch run.
 *
 * The coordinator never trains: it aggregates sparse updates and applies the
 * outer step. Only the spec is real here, so a PyTorch run has the same
 * coordinator as a reference run.
 */
import type { ModelSpec, Params } from "./params.ts";
import type { TrainableModel } from "./reference-model.ts";

export function workerPlaceholderModel(spec: ModelSpec): TrainableModel {
  return {
    name: spec.arch,
    spec,
    init: (): Params => {
      throw new Error("the coordinator does not train; only peers do");
    },
    lossAndGrad: () => {
      throw new Error("the coordinator does not train; only peers do");
    },
    samplerOptions: () => ({ contextLength: 8, batchSize: 8 }),
  };
}
