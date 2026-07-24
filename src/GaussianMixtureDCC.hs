{-# LANGUAGE ExtendedDefaultRules #-}
{-# LANGUAGE OverloadedStrings #-}
module GaussianMixtureDCC where
import AD
import Control.Monad
import Data.Number.Erf
import LazyPPLHMC hiding (uniform, logSumExp, findIndex)

import System.Random hiding (uniform)

import Data.List (findIndex)

import Graphics.Matplotlib hiding (density)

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

uniformDiscrete :: (Erf d, Ord d) => Int -> Int -> Prob d Int
uniformDiscrete l u = do
    x <- uniform
    return $ fromIntegral $ l + myFloor (x* fromIntegral (u-l+1))

myFloor :: (Floating d, Ord d) => d -> Int
myFloor x = go 0
  where
    go n
      | fromIntegral n > x = n - 1
      | otherwise          = go (n + 1)

gammaQs :: (Floating d, Ord d) => d -> [d]
gammaQs x = qs
  where
    e = exp (-x)
    q1 = e
    terms = tail $ scanl (\t k -> t * x / fromIntegral k) e [1..]  -- e^{-x} x^n/n!
    qs = q1 : zipWith (+) qs terms

poisson :: (Show d, Floating d, Erf d, InvErf d, Ord d) => d -> Prob d Int
poisson rate = do
  x <- uniform
  let cmf = gammaQs rate
  let (Just n) = findIndex (> x) cmf
  return $ fromIntegral n

linear :: Floating d => Prob d (d -> d)
linear =
  do
    a <- normal 0 3
    b <- normal 0 3
    let f = \x -> a * x + b
    return f

logSumExp :: (Floating a, Ord a) => [a] -> a
logSumExp [] = error "logSumExp: empty list"
logSumExp xs =
    let m = maximum xs
    in m + log (Prelude.sum (map (\x -> exp (x - m)) xs))

multivariateNormal :: (Floating d, Ord d) => d -> d -> Int -> Prob d [d]
multivariateNormal mean sigma dims = do
    x <- replicateM dims stdnormal
    return $ map (\t -> mean + t * sigma) x

uniformMeans :: (Erf d, Floating d, Ord d) => d -> Int -> Prob d [d]
uniformMeans c dims = do
    x <- replicateM dims uniform
    return $ map (* c) x

multivariateNormalLogPdf :: (Floating d, Ord d) => [d] -> d -> [d] -> d
multivariateNormalLogPdf mean sigma x =
    Prelude.sum $ zipWith (\m xi -> normalLogPdf m sigma xi) mean x

gaussianMixture :: (Floating d, Ord d, Show d) => Int -> Int -> d -> (Int -> Prob d [d]) -> [[d]] -> Meas d [[d]]
gaussianMixture dims nbComp sigma prior dataset =
    do
        means <- replicateM nbComp (sample (prior dims))
        forM_ dataset (\datapoint -> scoreLog (logSumExp (map (\mean -> multivariateNormalLogPdf mean sigma datapoint) means) - log (fromIntegral nbComp)))
        return means

plotMixture :: String -> [[Double]] -> [[Double]]-> [[Double]]-> IO ()
plotMixture filename dataset true_means means =
    do  putStrLn $ "Plotting " ++ filename ++ "..."
        file filename $ (scatter (map head dataset) (map (\xs -> xs!!1) dataset) @@ [o2 "c" "pink", o2 "alpha" 0.08] % (scatter (map head true_means) (map (\xs -> xs!!1) true_means) @@ [o2 "c" "blue", o2 "alpha" 1.0]) % (scatter (map head means) (map (\xs -> xs!!1) means) @@ [o2 "c" "red", o2 "alpha" 1.0]))
        putStrLn "Done."
        return ()


gaussianMixtureModel :: (Floating d, Ord d, Show d) => Int -> d -> Prob d Int -> (Int -> Prob d [d]) -> [[d]] -> Meas d [[d]]
gaussianMixtureModel dims sigma priorNbComp priorMeans dataset =
    do
        k <- sample priorNbComp
        let nbComp = k + 1
        m <- replicateM nbComp (sample (priorMeans dims))
        let means = map (\(xs, k) -> ((20/(fromIntegral nbComp))*(head xs + (fromIntegral k))):(tail xs) ) (zip m [0..])
        forM_ dataset (\datapoint -> scoreLog (logSumExp (map (\mean -> multivariateNormalLogPdf mean sigma datapoint) means) - log (fromIntegral nbComp)))
        return means

gaussianMixtureModel2  :: (Floating d, Ord d, Show d) => Int -> d -> (Int -> Prob d [d]) -> [[d]] -> Meas d [[d]]
gaussianMixtureModel2 dims sigma priorMeans dataset =
    do
        let nbComp = 9
        means <- replicateM nbComp (sample (priorMeans dims))
        forM_ dataset (\datapoint -> scoreLog (logSumExp (map (\mean -> multivariateNormalLogPdf mean sigma datapoint) means) - log (fromIntegral nbComp)))
        return means

getDataset g n f =
    let Tree x xs = randomTree g
    in map (\i -> fst (runMeas (sample f) (xs!!i))) [0..n-1]


runGaussianMixtureModel (algName, eps, steps, count, warmup, dims, nbComp, trueMeans, trainDataset, testDataset, modelId, poRate, sigma, rep) =
    do
        let g = mkStdGen rep
        let (alg, alg2, alg_kernel, filename) =
                case algName of
                    "hmc" -> ("lazyHMCmod", "lazyHMCmod", mh g (hmcKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/gmmDCC/gmmDCC_dims" ++ show dims ++ "_num_mix" ++ show nbComp ++ "_po_rate" ++ show (primal poRate) ++ "_std" ++ show sigma ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyHMCmod" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcosc" -> ("lazyHMCOsc", "lazyHMCOsc", mh g (hmcOscKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/gmmDCC/gmmDCC_dims" ++ show dims ++ "_num_mix" ++ show nbComp ++ "_po_rate" ++ show (primal poRate) ++ "_std" ++ show sigma ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyHMCOsc" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "nuts" -> ("lazyNUTS", "lazyNUTS", mh g (nutsKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/gmmDCC/gmmDCC_dims" ++ show dims ++ "_num_mix" ++ show nbComp ++ "_po_rate" ++ show (primal poRate) ++ "_std" ++ show sigma ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyNUTS" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "lmh" -> ("lazyLMH", "lazyLMH", mh g (lmhKernel eps) warmup Nothing, "samples_produced/gmmDCC/gmmDCC_dims" ++ show dims ++ "_num_mix" ++ show nbComp ++ "_po_rate" ++ show (primal poRate) ++ "_std" ++ show sigma ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyLMH" ++ "__count" ++ show count ++ "_p" ++ show eps ++ "_warmup" ++ show warmup ++ ".json")
                    _ -> error "Unknown algorithm"

        let nagataDataset = map (map toNagata) trainDataset
        print $ "start rep " ++ show rep
        print filename
        start <- getCPUTime
        fs <- alg_kernel (gaussianMixtureModel dims (toNagata sigma) (poisson poRate) (uniformMeans (toNagata 1)) nagataDataset)
        let samples = take count $ drop warmup $ map fst fs
        let results = map (map (map primal)) samples
        results `deepseq` return ()
        end <- getCPUTime
        let time = fromIntegral (end - start) / (10^12)
        print(time)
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
                            [ "po_rate" .= primal poRate,
                            "dims" .= dims,
                            "num_mix" .= nbComp,
                            "std" .= sigma
                            ],
                        "data_info" .= object
                            [ "test_data" .= testDataset,
                            "train_data" .= trainDataset,
                            "data_means" .= trueMeans
                            ],
                        "model_id" .= modelId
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
            [ ("hmc", 0.05, 20, 2000, 0), ("hmcosc", 0.05, 20, 2000,0), ("nuts", 0.1, 5, 2000, 0), ("lmh", 0.5, 10, 40000, 0)]

    let seeds =
            case getArgMaybe "--seed" of
                Just s ->
                    case readMaybe s of
                        Just seed -> [seed]
                        Nothing -> error "Seed must be an integer"
                Nothing -> [0..9]

    let modelId = 0
    bs <- B.readFile "datasets/gmmDCC/dims1_num_mix5_po_rate9_std1.5_id0.json"
    let parsed = decode bs :: Maybe [[[Double]]]

    case parsed of
        Just [trueMeans, trainData, testData] -> do
            if null args
                then do
                    putStrLn "No args provided, running default configs with seeds 0 to 9"
                    mapM_ (\(alg, eps, steps, count, warmup) ->
                        mapM_ (\seed -> do
                            putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                            runGaussianMixtureModel (alg, eps, steps, count, warmup, 1, 5, trueMeans, trainData, testData, modelId, 9, 1.5, seed)
                            ) seeds
                        ) defaultConfigs

                else do
                    let alg    = getArgDef "--alg" "hmc"
                    let eps    = getArgNum "--eps" 0.05
                    let steps  = getArgNum "--steps" 20
                    let count  = getArgNum "--count" 2000
                    let warmup = getArgNum "--warmup" 0

                    mapM_ (\seed -> do
                        putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                        runGaussianMixtureModel (alg, eps, steps, count, warmup, 1, 5, trueMeans, trainData, testData, modelId, 9, 1.5, seed)
                        ) seeds

        Just _ -> putStrLn "Unexpected JSON structure "
        Nothing -> putStrLn "Failed to parse JSON"