{-# LANGUAGE ExtendedDefaultRules #-}
{-# LANGUAGE OverloadedStrings #-}
module Walk where
import AD
import Data.Number.Erf
import LazyPPLHMC hiding (uniform, logSumExp, findIndex)

import System.Random hiding (uniform)

import Data.List (find)

import Data.Aeson
import qualified Data.ByteString.Lazy as B

import System.Environment (getArgs)
import System.Directory (createDirectoryIfMissing)
import System.FilePath (takeDirectory)
import Text.Read (readMaybe)

import System.CPUTime
import Control.DeepSeq (deepseq)

normal :: Floating d => d -> d -> Prob d d
normal m s = do { x <- stdnormal; return $ s * x + m }
uniform :: Erf d => Prob d d
uniform = do { x <- normal 0 1; return $ normcdf x}




walkModel :: (Floating d, Ord d, Show d, Erf d) => d -> Meas d d
walkModel distLim = do
        startSample <- sample uniform
        let start = (3 * startSample)
        finalDistance <- walkStep start 0
        scoreLog (normalLogPdf 1.1 0.1 finalDistance)
        return start
    where
        walkStep position distance
            | position <= 0 || distance >= distLim = return distance
            | otherwise = do
                stepSample <- sample uniform
                let step = 2 * stepSample - 1
                walkStep (position + step) (distance + abs step)

walkModelLazy :: (Floating d, Ord d, Show d, Erf d) => d -> Meas d d
walkModelLazy distLim = do
        startSample <- sample uniform
        stepSamples <- sample iiduniform
        let steps = map (\x -> 2*x-1) stepSamples
        let start = (3 * startSample)
        let positions = scanl (+) start steps
        let distances = scanl (+) 0 (map abs steps)
        case find (\(p, d) -> p <= 0 || d >= distLim) (zip positions distances) of
            Just (finalPos, finalDistance) -> scoreLog (normalLogPdf 1.1 0.1 finalDistance)
            Nothing -> score 0
        return start


runWalk (algName, eps, steps, count, warmup, distLim, rep) =
    do
        let g = mkStdGen rep
        let (alg, alg2, alg_kernel, filename) =
                case algName of
                    "hmc" -> ("lazyHMCmod", "lazyHMCmod", mh g (hmcKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/walk/walkLazy_dist_lim" ++ show distLim ++ "-" ++ show rep ++ "_" ++ alg ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcosc" -> ("lazyHMCOsc", "lazyHMCOsc", mh g (hmcOscKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/walk/walkLazy_dist_lim" ++ show distLim ++ "-" ++ show rep ++ "_" ++ alg ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcoriginal" -> ("lazyHMCoriginal", "lazyHMCoriginal", mh g (hmcOriginalKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/walk/walkLazy_dist_lim" ++ show distLim ++ "-" ++ show rep ++ "_" ++ alg ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "nuts" -> ("lazyNUTS", "lazyNUTS", mh g (nutsKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/walk/walkLazy_dist_lim" ++ show distLim ++ "-" ++ show rep ++ "_" ++ alg ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "lmh" -> ("lazyLMH", "lazyLMH", mh g (lmhKernel eps) warmup Nothing, "samples_produced/walk/walkLazy_dist_lim" ++ show distLim ++ "-" ++ show rep ++ "_" ++ alg ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_warmup" ++ show warmup ++ ".json")
                    _ -> error "Unknown algorithm"

        print $ "start rep " ++ show rep
        print filename
        start <- getCPUTime
        fs <- alg_kernel (walkModelLazy (toNagata distLim))
        let results = map primal $ take count $ drop warmup $ map fst fs 
        results `deepseq` return ()
        end <- getCPUTime
        let time = fromIntegral (end - start) / (10^12)
        let jsonVal = object
                [ "metadata" .= object
                    [ "alg" .= String alg2,
                    "eps" .= eps,
                    "leapfrog_steps" .= steps,
                    "count" .= count,
                    "warmup" .= warmup
                    ],
                alg2 .= object
                    [ "eps" .= eps,
                    "leapfrog_steps" .= steps,
                    "warmup" .= warmup,
                    "time" .= time,
                    "samples" .= results,
                    "model_info" .= object
                        [ "model_hyperparam" .= object
                            [ "dist_lim" .= distLim
                            ],
                        "data_info" .= object
                            [ 
                            ]
                        ]
                    ]
                ]
        createDirectoryIfMissing True (takeDirectory filename)
        B.writeFile filename (encode jsonVal)
        print "done"


main :: IO ()
main = do
    args <- getArgs

    let getArgMaybe name =
            case dropWhile (/= name) args of
                (_:val:_) -> Just val
                _         -> Nothing

    let getArgDef name def =
            case getArgMaybe name of
                Just v  -> v
                Nothing -> def

    let getArgNum name def =
            case getArgMaybe name of
                Just v  -> maybe def id (readMaybe v)
                Nothing -> def

    let defaultConfigs = [ ("hmc", 0.1, 5, 1300, 100, 10), ("hmcosc", 0.1, 5, 1300, 100, 10), ("nuts", 0.1, 5, 1300, 100, 10), ("lmh", 0.5, 10, 20000, 0, 10)]

    let seeds =
            case getArgMaybe "--seed" of
                Just s ->
                    case readMaybe s of
                        Just seed -> [seed]
                        Nothing -> error "Seed must be an integer"
                Nothing -> [0..9]

    if null args
        then do
            putStrLn "No args provided, running default configs with seeds 0 to 9"
            mapM_ (\(alg, eps, steps, count, warmup, dist) ->
                mapM_ (\seed -> do
                    putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                    runWalk (alg, eps, steps, count, warmup, dist, seed)
                    ) seeds
                ) defaultConfigs

        else do
            let alg    = getArgDef "--alg" "hmc"
            let eps    = getArgNum "--eps" 0.1
            let steps  = getArgNum "--steps" 5
            let count  = getArgNum "--count" 1300
            let warmup = getArgNum "--warmup" 100
            let dist   = getArgNum "--dist" 10

            mapM_ (\seed -> do
                putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                runWalk (alg, eps, steps, count, warmup, dist, seed)
                ) seeds
            