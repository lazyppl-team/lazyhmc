{-# LANGUAGE ExtendedDefaultRules #-}
{-# LANGUAGE OverloadedStrings #-}
module Poly where
import AD
import Control.Monad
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
    terms = tail $ scanl (\t k -> t * x / fromIntegral k) e [1..]
    qs = q1 : zipWith (+) qs terms

poisson :: (Show d, Floating d, Erf d, InvErf d, Ord d) => d -> Prob d Int
poisson rate = do
  x <- uniform
  let cmf = gammaQs rate
  let (Just n) = findIndex (> x) cmf
  return $ fromIntegral n

logSumExp :: (Floating a, Ord a) => [a] -> a
logSumExp [] = error "logSumExp: empty list"
logSumExp xs =
    let m = maximum xs
    in m + log (Prelude.sum (map (\x -> exp (x - m)) xs))

mean1 :: Floating d => [d] -> d
mean1 xs = Prelude.sum xs / fromIntegral (length xs)

std1 :: (Floating d, Ord d) => [d] -> d
std1 xs =
    let m = mean1 xs
        v = Prelude.sum (map (\x -> (x - m) * (x - m)) xs) / fromIntegral (length xs)
        s = sqrt v
    in if s < 1e-6 then 1e-6 else s

polyEval :: Floating d => [d] -> d -> d
polyEval coeffs x = go coeffs 0 1 0
  where
    go [] _ _ acc = acc
    go (c:cs) j p acc = go cs (j+1) (p*x) (acc + c*p)

polyModel :: (Floating d, Ord d, Erf d, InvErf d, Show d)
         => d -> d -> d -> d -> Int -> [Double] -> [Double] -> Meas d [d]
polyModel poRate coefStd alpha noiseStd minDegree xTrain yTrain =
    do
        let xs0 = map realToFrac xTrain
        let ys0 = map realToFrac yTrain
        let xMean = mean1 xs0
        let xStd = std1 xs0
        k <- sample (poisson poRate)
        let deg = k + minDegree
        bs <- forM [0..deg] (\j -> do
                let jf = fromIntegral (j+1)
                let sd = coefStd * exp ((-alpha) * log jf)
                sample (normal 0 sd)
            )
        let xs = map (\x -> (x - xMean) / xStd) xs0
        let ll = Prelude.sum $ zipWith (\x y -> normalLogPdf (polyEval bs x) noiseStd y) xs ys0
        scoreLog ll
        return bs

runPolyModel (algName, eps, steps, count, warmup, xTrain, yTrain, xTest, yTest, trueCoeffs, modelId, poRate, coefStd, alpha, noiseStd, minDegree, rep) =
    do
        let g = mkStdGen rep
        let (alg, alg2, alg_kernel, filename) =
                case algName of
                    "hmc" -> ("lazyHMCmod", "lazyHMCmod", mh g (hmcKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/poly/poly_po_rate" ++ show (primal poRate) ++ "_coefstd" ++ show coefStd ++ "_alpha" ++ show alpha ++ "_noisestd" ++ show noiseStd ++ "_mindeg" ++ show minDegree ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyHMCmod" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "hmcosc" -> ("lazyHMCOsc", "lazyHMCOsc", mh g (hmcOscKernel(LFConfig eps steps 0)) warmup Nothing, "samples_produced/poly/poly_po_rate" ++ show (primal poRate) ++ "_coefstd" ++ show coefStd ++ "_alpha" ++ show alpha ++ "_noisestd" ++ show noiseStd ++ "_mindeg" ++ show minDegree ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyHMCOsc" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "nuts" -> ("lazyNUTS", "lazyNUTS", mh g (nutsKernel (LFConfig eps steps 0)) warmup Nothing, "samples_produced/poly/poly_po_rate" ++ show (primal poRate) ++ "_coefstd" ++ show coefStd ++ "_alpha" ++ show alpha ++ "_noisestd" ++ show noiseStd ++ "_mindeg" ++ show minDegree ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyNUTS" ++ "__count" ++ show count ++ "_eps" ++ show eps ++ "_leapfrogsteps" ++ show steps ++ "_warmup" ++ show warmup ++ ".json")
                    "lmh" -> ("lazyLMH","lazyLMH", mh g (lmhKernel eps) warmup Nothing, "samples_produced/poly/poly_po_rate" ++ show (primal poRate) ++ "_coefstd" ++ show coefStd ++ "_alpha" ++ show alpha ++ "_noisestd" ++ show noiseStd ++ "_mindeg" ++ show minDegree ++ "_id" ++ show modelId ++ "-" ++ show rep ++ "_" ++ "lazyLMH" ++ "__count" ++ show count ++ "_p" ++ show eps ++ "_warmup" ++ show warmup ++ ".json")
                    _ -> error "Unknown algorithm"

        print $ "start rep " ++ show rep
        print filename
        start <- getCPUTime
        fs <- alg_kernel (polyModel poRate (toNagata coefStd) (toNagata alpha) (toNagata noiseStd) minDegree xTrain yTrain)
        let samples = take count $ drop warmup $ map fst fs
        let results = map (map primal) samples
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
                            "coef_std" .= coefStd,
                            "alpha" .= alpha,
                            "noise_std" .= noiseStd,
                            "min_degree" .= minDegree
                            ],
                        "data_info" .= object
                            [ "x_train" .= xTrain,
                            "y_train" .= yTrain,
                            "x_test" .= xTest,
                            "y_test" .= yTest,
                            "true_coeffs" .= trueCoeffs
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
            [ ("hmc", 0.005, 64, 3000, 0), ("nuts", 0.005, 6, 3000, 0), ("lmh", 0.5, 10, 1000000, 0)]

    let seeds =
            case getArgMaybe "--seed" of
                Just s ->
                    case readMaybe s of
                        Just seed -> [seed]
                        Nothing -> error "Seed must be an integer"
                Nothing -> [0..9]

    let modelId = 0
    bs <- B.readFile "datasets/poly/poly_alpha0.0_coef_std0.5_min_degree1_noise_std0.25_po_rate4.0_true_degree5_id_0.json"
    let parsed = decode bs :: Maybe [[Double]]

    case parsed of
        Just [xTrain, yTrain, xTest, yTest, trueCoeffs] -> do
            let poRate = 4
            let coefStd = 0.5
            let alpha = 0
            let noiseStd = 0.25
            let minDegree = 1

            if null args
                then do
                    putStrLn "No args provided, running default configs with seeds 0 to 9"
                    mapM_ (\(alg, eps, steps, count, warmup) ->
                        mapM_ (\seed -> do
                            putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                            runPolyModel (alg, eps, steps, count, warmup, xTrain, yTrain, xTest, yTest, trueCoeffs, modelId, poRate, coefStd, alpha, noiseStd, minDegree, seed)
                            ) seeds
                        ) defaultConfigs

                else do
                    let alg    = getArgDef "--alg" "nuts"
                    let eps    = getArgNum "--eps" 0.005
                    let steps  = getArgNum "--steps" 6
                    let count  = getArgNum "--count" 3000
                    let warmup = getArgNum "--warmup" 0

                    mapM_ (\seed -> do
                        putStrLn $ "Running alg=" ++ alg ++ " seed=" ++ show seed
                        runPolyModel (alg, eps, steps, count, warmup, xTrain, yTrain, xTest, yTest, trueCoeffs, modelId, poRate, coefStd, alpha, noiseStd, minDegree, seed)
                        ) seeds

        Just _ -> putStrLn "Unexpected JSON structure "
        Nothing -> putStrLn "Failed to parse JSON"
