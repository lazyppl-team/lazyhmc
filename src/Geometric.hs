{-# LANGUAGE ExtendedDefaultRules #-}
{-# LANGUAGE OverloadedStrings #-}
module Geometric where
import AD
import Data.Number.Erf
import LazyPPLHMC hiding (uniform, logSumExp, findIndex)

import System.Random hiding (uniform)

import Data.List (findIndex)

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



geometric :: (Floating d, Ord d, Show d, Erf d) => d -> Meas d Int
geometric p = do
    x <- sample uniform
    if x < p
        then return 1
        else do
            n <- geometric p
            return (1 + n)

geometricLazy :: (Floating d, Ord d, Show d, Erf d) => d -> Meas d Int
geometricLazy p = do
    x <- sample iiduniform
    let (Just n) = findIndex (<p) x
    return (1+n)


runGeom (algName, eps, steps, count, warmup, p, rep) =
    do
        let g = mkStdGen rep
        let (alg, alg2, alg_kernel, filename) =
                case algName of
                    "hmc" -> ("lazyHMCmod", "lazyHMCmod", mh g (hmcKernel(LFConfig eps steps 0)) warmup Nothing,"samples_produced/geom/geomLazy_p" ++ show p ++ "-" ++ show rep ++ "_" ++ "lazyHMCmod" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcosc" -> ("lazyHMCOsc", "lazyHMCOsc", mh g (hmcOscKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/geom/geomLazy_p" ++ show p ++ "-" ++ show rep ++ "_" ++ "lazyHMCOsc" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcoriginal" -> ("lazyHMCoriginal", "lazyHMCoriginal", mh g (hmcOriginalKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/geom/geomLazy_p" ++ show p ++ "-" ++ show rep ++ "_" ++ "lazyHMCoriginal" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "nuts" -> ("lazyNUTS", "lazyNUTS", mh g (nutsKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/geom/geomLazy_p" ++ show p ++ "-" ++ show rep ++ "_" ++ "lazyNUTS" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "lmh" -> ("lazyLMH", "lazyLMH", mh g (lmhKernel eps) warmup Nothing, "samples_produced/geom/geomLazy_p" ++ show p ++ "-" ++ show rep ++ "_" ++ "lazyLMH" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_warmup" ++ show warmup ++ ".json")
                    _ -> error "Unknown algorithm"
        
        print $ "start rep " ++ show rep
        print filename
        start <- getCPUTime
        fs <- alg_kernel (geometricLazy (toNagata p))
        let results = take count $ drop warmup $ map fst fs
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
                            [ "p" .= p
                            ],
                        "data_info" .= object
                            [ 
                            ]
                        ]
                    ]
                ]
        createDirectoryIfMissing True (takeDirectory filename)
        B.writeFile filename (encode jsonVal)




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

    let defaultConfigs =
            [ ("hmc", 0.1, 15, 1300, 0, 0.2), ("hmcosc", 0.1, 15, 1300, 0, 0.2), ("nuts", 0.1, 5, 1300, 0, 0.2), ("lmh", 0.5, 10, 10000, 0, 0.2)]
            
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
            mapM_ (\(alg, eps, steps, count, warmup, p) ->
                mapM_ (\seed -> do
                    putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                    runGeom (alg, eps, steps, count, warmup, p, seed)
                    ) seeds
                ) defaultConfigs

        else do
            let alg    = getArgDef "--alg" "nuts"
            let eps    = getArgNum "--eps" 0.1
            let steps  = getArgNum "--steps" 5
            let count  = getArgNum "--count" 1300
            let warmup = getArgNum "--warmup" 0
            let p      = getArgNum "--p" 0.2

            mapM_ (\seed -> do
                putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                runGeom (alg, eps, steps, count, warmup, p, seed)
                ) seeds