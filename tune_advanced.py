import argparse
import json
import math
import os
import time

import numpy as np

from pathlib import Path
from typing import List, Tuple, Optional

from controllers.advanced import Controller as AdvancedController, DEFAULT_PARAMS
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--num_train_segs", type=int, default=300)
    parser.add_argument("--num_val_segs", type=int, default=50)
    parser.add_argument("--train_batch_segs", type=int, default=50)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--elite_frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sigma0", type=float, default=0.15)
    parser.add_argument("--sigma_decay", type=float, default=0.98)
    parser.add_argument("--min_sigma", type=float, default=0.02)
    parser.add_argument("--train_stride", type=int, default=1)
    parser.add_argument("--save_path", type=str, default="advanced_params.json")
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--show_population_progress", action="store_true")
    return parser.parse_args()


def listSegFiles(dataPath: Path) -> List[Path]:
    if dataPath.is_file():
        return [dataPath]

    files = sorted([p for p in dataPath.iterdir() if p.is_file() and p.suffix.lower() == ".csv"])
    if len(files) == 0:
        raise RuntimeError("No .csv segments found under data_path")

    return files


def evalParamsOnSegs(modelPath: str, segFiles: List[Path], params: List[float]) -> float:
    model = TinyPhysicsModel(modelPath, debug=False)
    controller = AdvancedController(params=params)

    total = 0.0
    for segPath in segFiles:
        sim = TinyPhysicsSimulator(model, str(segPath), controller=controller, debug=False)
        costs = sim.rollout()
        total += float(costs["total_cost"])

    return total / float(len(segFiles))


def _evalOne(args) -> float:
    modelPath, segFiles, params = args
    return evalParamsOnSegs(modelPath, segFiles, params)


def safeMeanStd(elites: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(elites, axis=0)
    std = np.std(elites, axis=0)
    std = np.maximum(std, 1e-8)
    return mean, std


def saveParams(path: Path, params: np.ndarray, meta: dict) -> None:
    payload = {
        "params": [float(x) for x in params.tolist()],
        "meta": meta,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    args = parseArgs()

    if args.population < 4:
        raise RuntimeError("--population must be >= 4")

    eliteCount = int(math.ceil(args.population * args.elite_frac))
    eliteCount = int(np.clip(eliteCount, 2, args.population))

    modelPath = str(Path(args.model_path))
    dataPath = Path(args.data_path)
    segFiles = listSegFiles(dataPath)

    rng = np.random.default_rng(args.seed)
    rng.shuffle(segFiles)

    trainFiles = segFiles[: args.num_train_segs]
    valFiles = segFiles[args.num_train_segs : args.num_train_segs + args.num_val_segs]
    if len(valFiles) == 0:
        valFiles = trainFiles[: max(1, min(10, len(trainFiles)))]

    if args.train_stride > 1:
        trainFiles = trainFiles[:: args.train_stride]

    savePath = Path(args.save_path)

    mean = np.array(DEFAULT_PARAMS, dtype=np.float64)
    std = np.ones_like(mean) * float(args.sigma0)

    bestParams = mean.copy()
    bestTrain = float("inf")
    bestVal = float("inf")

    print(f"Train segs: {len(trainFiles)}, Val segs: {len(valFiles)}")
    print(f"Train batch segs: {min(args.train_batch_segs, len(trainFiles))}")
    print(f"Population: {args.population}, Elite: {eliteCount}, Workers: {args.max_workers}")
    print(f"Saving params to: {savePath}")

    t0 = time.time()
    for it in range(args.iters):
        iterStart = time.time()
        sigma = float(np.maximum(np.maximum(std, args.min_sigma), 0.0).mean())

        population = rng.normal(loc=mean, scale=std, size=(args.population, mean.size))
        population[0] = bestParams

        trainBatch = trainFiles
        if args.train_batch_segs > 0 and args.train_batch_segs < len(trainFiles):
            idx = rng.choice(len(trainFiles), size=int(args.train_batch_segs), replace=False)
            trainBatch = [trainFiles[int(i)] for i in idx]

        if args.log_every > 0 and (it % args.log_every) == 0:
            print(f"iter={it:03d} scoring population (segs={len(trainBatch)})...")

        scores = _scorePopulation(
            modelPath,
            trainBatch,
            population,
            maxWorkers=args.max_workers,
            showProgress=args.show_population_progress,
            iteration=it,
        )

        scoresArr = np.array(scores, dtype=np.float64)
        order = np.argsort(scoresArr)
        elites = population[order[:eliteCount]]

        mean, std = safeMeanStd(elites)
        std = np.maximum(std * float(args.sigma_decay), float(args.min_sigma))

        trainScore = float(scoresArr[order[0]])
        valScore = evalParamsOnSegs(modelPath, valFiles, population[order[0]].tolist())

        if trainScore < bestTrain:
            bestTrain = trainScore
            bestVal = valScore
            bestParams = population[order[0]].copy()

        elapsed = time.time() - t0
        if args.log_every > 0 and (it % args.log_every) == 0:
            print(
                f"iter={it:03d} train_best={trainScore:8.3f} val_best={valScore:8.3f} "
                f"best_train={bestTrain:8.3f} best_val={bestVal:8.3f} sigma~={sigma:6.4f} "
                f"iter_s={(time.time() - iterStart):6.1f} elapsed_s={elapsed:7.1f}"
            )

        meta = {
            "seed": int(args.seed),
            "iters_completed": int(it + 1),
            "population": int(args.population),
            "elite_frac": float(args.elite_frac),
            "sigma0": float(args.sigma0),
            "sigma_decay": float(args.sigma_decay),
            "min_sigma": float(args.min_sigma),
            "num_train_segs": int(len(trainFiles)),
            "num_val_segs": int(len(valFiles)),
            "train_stride": int(args.train_stride),
            "best_train": float(bestTrain),
            "best_val": float(bestVal),
        }
        saveParams(savePath, bestParams, meta)

    print(f"Saved best params to: {savePath}")
    return 0


def _scorePopulation(
    modelPath: str,
    trainFiles: List[Path],
    population: np.ndarray,
    maxWorkers: int,
    showProgress: bool,
    iteration: int,
) -> List[float]:
    if maxWorkers is None or maxWorkers <= 0:
        scores = []
        iterator = range(population.shape[0])
        if showProgress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, total=population.shape[0], desc=f"iter {iteration:03d} pop", leave=False)
            except Exception:
                iterator = range(population.shape[0])

        for i in iterator:
            scores.append(evalParamsOnSegs(modelPath, trainFiles, population[i].tolist()))
        return scores

    try:
        from concurrent.futures import ProcessPoolExecutor, as_completed
    except Exception:
        scores = []
        for i in range(population.shape[0]):
            scores.append(evalParamsOnSegs(modelPath, trainFiles, population[i].tolist()))
        return scores

    work = [(modelPath, trainFiles, population[i].tolist()) for i in range(population.shape[0])]
    results = [None] * population.shape[0]

    with ProcessPoolExecutor(max_workers=maxWorkers) as ex:
        futures = {ex.submit(_evalOne, work[i]): i for i in range(len(work))}

        iterator = as_completed(futures)
        if showProgress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, total=len(futures), desc=f"iter {iteration:03d} pop", leave=False)
            except Exception:
                iterator = as_completed(futures)

        for fut in iterator:
            idx = futures[fut]
            results[idx] = float(fut.result())

    return [float(x) for x in results]


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())

