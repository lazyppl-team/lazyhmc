{-# LANGUAGE GeneralizedNewtypeDeriving, 
    ScopedTypeVariables,
    RankNTypes, BangPatterns, DeriveFunctor #-}
module LazyPPLHMC where

import Control.Monad.Trans.Writer
import Control.Monad.Trans.Class
import Data.Monoid
import System.Random hiding (uniform)
import Control.Monad
import Control.Monad.Extra
import Control.Monad.State.Lazy (State, put, get, runState)

import Control.DeepSeq
import Control.Exception (evaluate)

import System.IO.Unsafe

import GHC.Exts.Heap
import Unsafe.Coerce

import qualified Data.Map as M
import qualified Data.List as L (lookup)

import Debug.Trace

import AD
import Data.Number.Erf

{- | This file defines
    1. Two monads: 'Prob' (for probabilities) and 'Meas' (for unnormalized probabilities)
    2. 'mh' (Metropolis-Hastings algorithm, parameterized by a kernel)
    3. The MH kernels: lazyLMH ('lmhKernel', POPL 2023), MALA ('malaKernel',
       not used in the paper experiments), the gradient-based lazyHMC variants
       lazyHMC1 ('hmcKernel'), lazyHMC2 ('hmcOscKernel'), lazyHMC3
       ('hmcOriginalKernel'), and lazyNUTS ('nutsKernel').

    This differs from the original LazyPPL.hs in that it uses standard normals
    instead of uniforms to populate the tree.
-}

-- | A 'Tree' is a lazy, infinitely wide and infinitely deep tree, labelled by d (Doubles, or dual numbers)
-- | Our source of randomness will be a Tree, populated by gaussian choices for each label.
-- | Often people would just use a list or stream instead of a tree.
-- | But a tree allows us to be lazy about how far we are going all the time.
data Tree d = Tree d [Tree d]
  deriving (Functor, Show)

-- | A probability distribution over a is 
-- | a function 'Tree d -> a'
-- | The idea is that it uses up bits of the tree as it runs
-- | The parameter d specifies the type of real numbers used for
-- | probabilities. Typically d will be Double or dual numbers.
newtype Prob d a = Prob (Tree d -> a)

-- | Two key things to do with trees:
-- | Split tree splits a tree in two (bijectively)
-- | Get the label at the head of the tree and discard the rest
splitTree :: Tree d -> (Tree d , Tree d)
splitTree (Tree r (t : ts)) = (t , Tree r ts)

stdnormal :: Prob d d
stdnormal = Prob $ \(Tree r _) -> r

-- | In contrast to the original LazyPPL, here the distribution is a derived construct.
uniform :: Erf d => Prob d d
uniform = do { x <- stdnormal ; return $ normcdf x}


-- | Probabilities form a monad.
-- | Sequencing is done by splitting the tree
-- | and using different bits for different computations.
instance Monad (Prob d) where
  return a = Prob $ const a
  (Prob m) >>= f = Prob $ \g ->
    let (g1, g2) = splitTree g
        (Prob m') = f (m g1)
    in m' g2
instance Functor (Prob d) where fmap = liftM
instance Applicative (Prob d) where {pure = return ; (<*>) = ap}

{- | An unnormalized measure is represented by a probability distribution over pairs of a weight and a result 
     In contrast to original LazyPPL, we use a log weight here, rather than using log numbers.
-}
newtype Meas d a = Meas {unMeas :: WriterT (Sum d) (Prob d) a }
  deriving(Functor, Applicative, Monad)

{- | The two key methods for Meas are sample (from a probability) and score (aka factor, weight) -}
score :: Floating d => d -> Meas d ()
score r = Meas $ tell $ Sum $ log r

scoreLog :: d -> Meas d ()
scoreLog r = Meas $ tell $ Sum r

sample :: Num d => Prob d a -> Meas d a
sample p = Meas $ lift p


{- | Preliminaries for the simulation methods. Generate a tree with normal random labels
    This uses 'split' to split a random seed -}
randomTree :: RandomGen g => g -> Tree Double
randomTree g = let (a,g') = random g in
               let x = invnormcdf a in
               Tree x (randomTrees g')
randomTrees :: RandomGen g => g -> [Tree Double]
randomTrees g = let (g1,g2) = split g in randomTree g1 : randomTrees g2

{- | 'runProb' runs a probability deterministically, given a source of randomness -}
runProb :: Prob d a -> Tree d -> a
runProb (Prob a) = a

runMeas :: Meas d a -> Tree d -> (a,d)
runMeas (Meas m) t = let (x,Sum w) = runProb (runWriterT m) t in (x,w)

-- A minimal example with one dimension. 

minExample :: (Floating d) => Meas d d
minExample = do
   x <- sample stdnormal
   score x
   return x

-- | The dualizeTree function takes an infinite tree of
--   Doubles to an infinite tree of dual numbers.
--
--   The idea is that every element in the tree is a variable/parameter.
--   Hence, if d is the (primal) value of the n-th element,
--   then its tangent is the one-hot vector whose n-th component is 1.
--   Because we are using a sparse map representation of the vector,
--   we represent this with the singleton map {n |-> 1}.

dualizeTree :: Tree Double -> Tree (Nagata Integer Double) 
dualizeTree = goT 0 1
  where 
    goT !n !i (Tree d ts) = Tree (N d (M.singleton n 1)) (goF (n+i) i ts) 

    goF !n !i (t:ts) = goT n (2*i) t : goF (n+i) (2*i) ts


getSites :: PTree -> [Integer]
getSites p = goT 0 1 p 
  where 
    goT !n !i (PTree (Just v) ts) = n:goF (n+i) i ts
    goT !n !i (PTree Nothing ts) = goF (n+i) i ts
    goF _ _ [] = []
    goF !n !i (Nothing:ts) = goF (n+i) (2*i) ts
    goF !n !i ((Just pt):ts) = concat [goT n (2*i) pt, goF (n+i) (2*i) ts]
    
    




test :: Show a => Meas (Nagata Integer Double) a -> IO ()
test p = 
  do newStdGen
     g <- getStdGen
     let rs = dualizeTree (randomTree g)
     let r = runProb (runWriterT (unMeas p)) rs
     print r
     
-- -------------------------------------------------------------------------------
-- A variant of minExample that scores based on the distance from 0.5

trivialExample :: (Floating d) => Meas d d
trivialExample =
  do x <- sample stdnormal
     score ((0.5 - x) * (0.5 - x))
     return x

-- -------------------------------------------------------------------------------

-- infinite sequence of uniform samples
iiduniform :: Erf d => Prob d [d]
iiduniform = do 
  x <- uniform
  xs <- iiduniform
  return $ x : xs

-- scale an infinite sequence of uniform samples by a random value, "a";
-- use these as steps in a random forwards-only walk 
-- use score to maximize the distance after the first 10 steps 
-- in consequence, "a" will be approx 1. 
minExampleNonParam :: (Floating d , Erf d) => Meas d d
minExampleNonParam = do
  a <- sample uniform
  steps <- sample $ map (a *) <$> iiduniform
  let xs = scanl1 (+) steps
  let d10 = xs !! 10
  score d10 
  return d10

--testNonParam :: IO ()
testNonParam = prettyAscent 100 0.01 minExampleNonParam

-- | Gradient ascent implementation that takes a number of iterations, a learning factor and
--   a measurement program. It maximizes the measurement program's score.
gradientAscent :: Double -> Meas (Nagata Integer Double) a -> IO [(a,Nagata Integer Double)]
gradientAscent = gradientOptimize (+)


gradientOptimize :: (Double -> Double -> Double) -> Double -> Meas (Nagata Integer Double) a -> IO [(a,Nagata Integer Double)]
gradientOptimize op alpha p =
  do newStdGen
     g <- getStdGen
     let rs = dualizeTree (randomTree g)
     return $ go rs
  where
    go rs =
       let (result,score) = runProb (runWriterT (unMeas p)) rs in
       (result,getSum score) : (go $ fmap (learn $ tangent $ getSum score) rs)

    learn dr (N x dx) = N (op x (alpha * M.findWithDefault 0 key dr)) dx
      where key = head (M.keys dx)

prettyAscent :: Int -> Double ->  Meas (Nagata Integer Double) a -> IO a
prettyAscent n alpha p = do
   rss <- gradientAscent alpha p
   forM [0..(n-1)] (\i -> do {let hdr = "* Iteration " ++ show (i + 1) ++ ":" in putStr hdr ; let (result,score) = (rss!!i) in putStrLn ("Log likelihood = " ++ show score) }) 
   return $ fst $  rss !! n

-- {-- | __Metropolis-Hastings__ (MH): Produce a stream of samples, using Metropolis Hastings
--     This is parameterized by a proposal kernel (with acceptance ratio).
-- 
--     The algorithm is as follows:
-- 
--     Top level: produces a stream of samples.
--     * Split the random number generator in two
--     * One part is used as the first seed for the simulation,
--     * and one part is used for the randomness in the MH algorithm.
-- 
--     Then, run 'step' over and over to get a stream of '(tree, result, weight)'s.
--     The stream of seeds is used to produce a stream of result/weight pairs.
-- 
--     NB There are three kinds of randomness in the step function.
--     1. The start tree 't', which is the source of randomness for simulating the
--     program m to start with. This is sort-of the point in the "state space".
--     2. The randomness needed to propose a new tree via the kernel ('g1')
--     3. The randomness needed to decide whether to accept or reject that ('g2')
--     The tree t is an argument and result,
--     but we use a state monad ('get'/'put') to deal with the other randomness '(g, g1, g2)'
-- 
--     Steps of the 'step' function:
--     1. Propose a new tree via the kernel 'k', which also returns the
--        components of the log acceptance ratio.
--     2. Compute the MH acceptance ratio (during warm-up iterations the
--        momentum term is excluded).
--     3. Accept or reject the proposed tree based on the MH ratio.
--     
-- --}
-- 

mh :: forall a g. (NFData a, RandomGen g) => g -> (forall g. RandomGen g => Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double))
      -> Int -> Maybe (Tree Double) -> Meas (Nagata Integer Double) a -> IO [(a, (Tree Double, Double))]
mh g k warmupSteps tstart m  = do
    -- The parameter k takes a monadic measure and a tree and proposes a new tree,
    -- also returning the acceptance ratio for the new tree.
    --
    -- Top level: produce a stream of samples.
    -- Split the random number generator in two
    -- One part is used as the first seed for the simulation,
    -- and one part is used for the randomness in the MH algorithm.
    let (g1,g2) = split g
    let t = case tstart of
          Nothing -> (randomTree g1, 0)
          Just tree -> (tree, 0)
    -- Now run step over and over to get a stream of (tree,result,weight)s.
    let (g3, g4) = split g2
    let (warmsamples, _) = runState (iterateM (step 1) t) g3
    let t' = if warmupSteps == 0 then t else (warmsamples !! (warmupSteps-1))
    let (samples,_) = runState (iterateM (step 0) t') g4
    -- The stream of seeds is used to produce a stream of result/weight pairs.
    return $ map (\(x, y) -> ((fst . runMeas m . dualizeTree) x, (x, y))) samples
    {- NB There are three kinds of randomness in the step function.
    1. The start tree 't', which is the source of randomness for simulating the
    program m to start with. This is sort-of the point in the "state space".
    2. The randomness needed to propose a new tree ('g1')
    3. The randomness needed to decide whether to accept or reject that ('g2')
    The tree t is an argument and result,
    but we use a state monad ('get'/'put') to deal with the other randomness '(g,g1,g2)' -}
    where step :: RandomGen g => Int -> (Tree Double, Double) -> State g (Tree Double, Double)
          step warmup (t, _) = do
            g <- get
            let (g1, g2) = split g
            -- Call k, which proposes a new tree and gives the log ratio for it.
            let (wlogratio, qlogratio, plogratio, t') = k warmup g1 m t
            let logratio = if warmup == 0 then wlogratio + qlogratio + plogratio else wlogratio + qlogratio
            let (r, g2') = (random g2)
            put g2'
            if r < min 1 (exp logratio) -- (trace ("-- Ratio: " ++ show logratio) (exp $ logratio))
              then return (t', logratio) -- trace ("---- Weight: " ++ show w') w')
              else return (t, logratio) -- trace ("---- Weight: " ++ show w) w)


-- | The gradient-free baseline kernel: lmhKernel

-- | Lightweight MH algorithm from POPL 2023
mutateTreeLMH :: forall g a. RandomGen g => Double -> g -> Meas (Nagata Integer Double) a -> Tree Double -> Tree Double
mutateTreeLMH p g m (Tree a ts) =
  let (a',g') = (random g :: (Double,g)) in
  let (a'',g'') = (random g' :: (Double,g)) in
  if a' < p then Tree (invnormcdf a'') (mutateTreesLMH p g'' m ts) else Tree a (mutateTreesLMH p g' m ts)
mutateTreesLMH :: RandomGen g => Double -> g ->  Meas (Nagata Integer Double) a -> [Tree Double] -> [Tree Double]
mutateTreesLMH p g m (t:ts) = let (g1,g2) = split g in mutateTreeLMH p g1 m t : mutateTreesLMH p g2 m ts

lmhKernel :: forall g a. RandomGen g => Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
lmhKernel p _ g m t = 
  let t' = mutateTreeLMH p g m t in
  let (_,N w _) = runMeas m (dualizeTree t) in 
  let (_,N w' _) = runMeas m (dualizeTree t') in 
  (w' - w, 0, 0, t')   


-- | Gaussian Random walk
mutateTreeGRW :: forall g a. RandomGen g => Double -> g -> Meas (Nagata Integer Double) a -> Tree Double -> Tree Double
mutateTreeGRW sigma g m (Tree a ts) =
  let (a',g') = (random g :: (Double,g)) in
  Tree (a + sigma * invnormcdf a') (mutateTreesGRW sigma g' m ts)

mutateTreesGRW :: RandomGen g => Double -> g ->  Meas (Nagata Integer Double) a -> [Tree Double] -> [Tree Double]
mutateTreesGRW sigma g m (t:ts) = let (g1,g2) = split g in mutateTreeGRW sigma g1 m t : mutateTreesGRW sigma g2 m ts

-- Lookup a vertex in a tree. Uses the same indexing as dualizeTree.
lookupTree :: Tree d -> Integer -> d
lookupTree (Tree x _) 0 = x
lookupTree (Tree x (t : ts)) n = if n `mod` 2 == 1 then lookupTree t (n `div` 2) else lookupTree (Tree x ts) (n `div` 2) 

merge [] x = x
merge x [] = x
merge (x:xs) (y:ys) | y < x     = y : merge (x:xs) ys
merge (x:xs) (y:ys) | x==y = merge xs (y:ys)
merge (x:xs) (y:ys) | x < y = x : merge xs (y:ys)


-- | MALA (Metropolis-adjusted Langevin algorithm)
-- | https://en.wikipedia.org/wiki/Metropolis-adjusted_Langevin_algorithm#Further_details
-- | Here, t is X_k and t' is X_{k+1}


malaKernel :: forall g a. RandomGen g => Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
malaKernel tau _ g m t =
  let (_,N w dw) = runMeas m (dualizeTree t) in
  let tprior = fmap (\x -> (1-tau) * x) t in -- X_k = (1-tau)X_k - added the gradient from the prior
  let t'' = mutateTreeGRW (sqrt(tau * (2 - tau))) g m tprior in -- X_k + 2\tau Normal 
  let t' = fmap (gradientStep dw) (dualizeTree t'') in -- X_k + tau grad log pi (X_k) + 2\tau Normal 
  let (_,N w' dw') = runMeas m t' in
  -- Calculate log MH ratio
  -- The q(x'|x) requires calculating the l2 norm of the whole space, which is infinite-dimensional.
  -- But the ratio of the q's will cancel in all dimensions
  -- except where one or the other gradients is non-zero.
  -- Find the union of the sites with non-zero gradient.
  let sites = merge (M.keys dw) (M.keys dw') in
  -- Find the log ratio as the sum of squares.
  -- It's ok to ignore dimensions where both gradients are zero. 
  let qlogratio = Prelude.sum [normalLogPdf 0 1 (primal (lookupTree t' i))| i <- sites] - Prelude.sum [normalLogPdf 0 1 (lookupTree t i)| i <- sites] in
  let plogratio = (1/(2*tau*(2-tau)))* (Prelude.sum [(lookupTree t i - (1 - tau) * primal (lookupTree t' i) - tau * M.findWithDefault 0 i dw')^2 | i <- sites] - Prelude.sum [(primal (lookupTree t' i)  - lookupTree tprior i  - tau * M.findWithDefault 0 i dw)^2 | i <- sites]) in
  (w' - w, qlogratio, - plogratio, fmap primal t') 
  where 
    gradientStep dr (N x dx) = N (x + (tau * M.findWithDefault 0 key dr)) dx
      where key = head (M.keys dx) 

-- hmcKernel - from MCMC using Hamiltonian dynamics by Neal
-- https://arxiv.org/abs/1206.1901

data LFConfig a = LFConfig {eps :: a , leapfrogSteps :: Int , selected :: Int}

simpleLeapfrog :: Double -> Double -> Int -> Meas (Nagata Integer Double) a -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> [Integer] -> (Tree (Nagata Integer Double), Tree (Nagata Integer Double), [Integer])
simpleLeapfrog _ _ 0 m q p sites = (q,p, sites)
simpleLeapfrog epsq epsp steps m q p sites = let
        q' = gradientStepQ epsq p q
        (_,N w dU_dq) = runMeas m q'
        p' = if (steps == 1) then p else gradientPrior (2*epsp) (fmap (gradientStepP (2*epsp) dU_dq) p) q'
    in if steps == 1 then (q', p, (merge sites (M.keys dU_dq))) else simpleLeapfrog epsq epsp (steps-1) m q' p' (merge sites (M.keys dU_dq))

simpleLeapfrog2 :: Double -> Double -> Double -> Int -> Meas (Nagata Integer Double) a -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> [Integer] -> (Tree (Nagata Integer Double), Tree (Nagata Integer Double), [Integer])
simpleLeapfrog2 _ _ _ 0 m q p sites = (q,p, sites)
simpleLeapfrog2 eps coseps sineps steps m q p sites = let
        (q', p') = gradientStepQ2 coseps sineps p q
        (_,N w dU_dq) = runMeas m q'
        p'' = if (steps == 1) then p' else (fmap (gradientStepP (eps) dU_dq) p')
    in if steps == 1 then (q', p'', (merge sites (M.keys dU_dq))) else simpleLeapfrog2 eps coseps sineps (steps-1) m q' p'' (merge sites (M.keys dU_dq))

gradientStepQ :: Double -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double)
gradientStepQ eps (Tree x xs) (Tree y ys)= let
        (N p _) = x
        (N q dq) = y
        q' = q + eps*p
        ts = zipWith (gradientStepQ eps) xs ys
      in Tree (N q' dq) ts

gradientStepQ2 :: Double -> Double -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> (Tree (Nagata Integer Double), Tree (Nagata Integer Double))
gradientStepQ2 eps1 eps2 (Tree x xs) (Tree y ys)= let
        (N p dp) = x
        (N q dq) = y
        q' = eps1*q + eps2*p
        p' = -eps2*q + eps1*p
        (ts, zs) = unzip $ zipWith (gradientStepQ2 eps1 eps2) xs ys
      in (Tree (N q' dq) ts, Tree (N p' dp) zs)

gradientStepP :: Double -> M.Map Integer Double -> Nagata Integer Double -> Nagata Integer Double
gradientStepP eps dr (N x dx) = N (x + (eps * M.findWithDefault 0 key dr)) dx
      where key = head (M.keys dx)

-- keeps only the sites of the first tree which is in s, the rest of the sites will be the ones from the second tree
keepOnly :: [Integer] -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double)
keepOnly s (Tree x xs) (Tree y ys) = let
        (N vx dx) = x
        (N vy dy) = y
        key = head (M.keys dx)
        x' = if (elem key s) then vx else vy
        in (Tree (N x' dx) (zipWith (keepOnly s) xs ys))
        

gradientPrior :: Double -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double) -> Tree (Nagata Integer Double)
gradientPrior eps (Tree x xs) (Tree y ys) = let
        (N p dp) = x
        (N q _) = y
        p' = p - eps*q
        ts = zipWith (gradientPrior eps) xs ys
      in Tree (N p' dp) ts

getEpsp :: Double -> Double
getEpsp eps = eps/(1+(sqrt (1- eps*eps)))

hmcOriginalKernel :: forall g a. (RandomGen g, NFData a) => LFConfig Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
hmcOriginalKernel lfc _ g m q =
  -- t :: Tree Double
  -- (dualizeTree t) :: Tree (Nagata Integer Double)
  -- (runMeas m (dualizeTree t)) :: (Nagata Integer Double, Nagata Integer Double)
  -- w :: Double
  -- dw :: (Map Integer Double)
  let (LFConfig eps' steps' selected) = lfc in
  let (x, N w dU_dq) = runMeas m (dualizeTree q) in
  let ptree0 = unsafePerformIO $ do { evaluate (rnf x); evaluate (rnf (N w dU_dq)); trunc q } in
  let sites0 = getSites ptree0 in
  -- The draws 'a' and 'b' are unused: unlike lazyHMC1/2 and lazyNUTS,
  -- lazyHMC3 does not jitter the step size. They are kept nonetheless,
  -- because removing them would change the generator state used for the
  -- momentum below, and hence the reproduced chains.
  let (a, g') = (random g :: (Double, g)) in
  let eps = eps' in
  let (b, g'') = random g' :: (Double, g) in
  let steps = steps' in
  let p = randomTree g'' in 
  let p' = gradientPrior (0.5*eps) (fmap (gradientStepP (0.5*eps) dU_dq) (dualizeTree p)) (dualizeTree q) in -- p_k - 1/2 epsilon grad log pi (q_k)
  -- considering the normal prior 
  let (q_prop, p'', _) = simpleLeapfrog eps (eps/2) steps m (dualizeTree q) p' []in
  let q_prop_primal = fmap primal q_prop in 
  let (x', N w' dU_dq') = runMeas m (dualizeTree q_prop_primal) in
  let ptree1 = unsafePerformIO $ do { evaluate (rnf x'); evaluate (rnf (N w' dU_dq')); trunc q_prop_primal } in
  let sites1 = getSites ptree1 in
  let p_prop = gradientPrior (0.5*eps) (fmap (gradientStepP (0.5*eps) dU_dq') p'') q_prop in
  -- Calculate log MH ratio
  -- Find the union of the sites with non-zero gradient.
  let sites = merge sites0 sites1 in
  let q_prop2 = keepOnly sites q_prop (dualizeTree q) in

  -- Find the log ratio for p as the sum of squares.
  -- It's ok to ignore dimensions where both gradients are zero. 
  let plogratio = Prelude.sum [lookupTree p i ^2| i <- sites] - Prelude.sum [primal (lookupTree p_prop i) ^2 | i <- sites] in
  let qlogratio = Prelude.sum [normalLogPdf 0 1 (primal (lookupTree q_prop i))| i <- sites] - Prelude.sum [normalLogPdf 0 1 (lookupTree q i)| i <- sites] in
  (w' - w, qlogratio, plogratio/2, fmap primal q_prop2) 

-- hmc kernel with the modified integrator
hmcKernel :: forall g a. (RandomGen g, NFData a) => LFConfig Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
hmcKernel lfc warmup g m q =
  -- t :: Tree Double
  -- (dualizeTree t) :: Tree (Nagata Integer Double)
  -- (runMeas m (dualizeTree t)) :: (Nagata Integer Double, Nagata Integer Double)
  -- w :: Double
  -- dw :: (Map Integer Double)
  let (LFConfig eps' steps' selected) = lfc in
  let (x, N w dU_dq) = runMeas m (dualizeTree q) in
  let (a, g') = random g :: (Double, g) in
  let epsq = (a + 0.5) * eps' in
  let epsp = getEpsp epsq in
  let (b, g'') = random g' :: (Double, g) in
  let steps = steps' in
  let p = randomTree g'' in 
  let p' = gradientPrior epsp (fmap (gradientStepP epsp dU_dq) (dualizeTree p)) (dualizeTree q) in  -- considering the normal prior 
  let (q_prop, p'', sites) = simpleLeapfrog epsq epsp steps m (dualizeTree q) p' (M.keys dU_dq) in
  let q_prop_primal = fmap primal q_prop in 
  let (x', N w' dU_dq') = runMeas m (dualizeTree q_prop_primal) in
  let p_prop = gradientPrior epsp (fmap (gradientStepP epsp dU_dq') p'') q_prop in
  -- Calculate log MH ratio
  -- Find the union of the sites with non-zero gradient.
  -- Find the log ratio for p as the sum of squares.
  -- It's ok to ignore dimensions where both gradients are zero. 
  let plogratio = Prelude.sum [lookupTree p i ^2| i <- sites] - Prelude.sum [primal (lookupTree p_prop i) ^2 | i <- sites] in
  let qlogratio = Prelude.sum [lookupTree q i ^2| i <- sites] - Prelude.sum [primal (lookupTree q_prop i) ^2 | i <- sites] in
  (w' - w, qlogratio/2, plogratio/2, fmap primal q_prop) 

hmcOscKernel :: forall g a. (RandomGen g, NFData a) => LFConfig Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
hmcOscKernel lfc _ g m q =
  -- t :: Tree Double
  -- (dualizeTree t) :: Tree (Nagata Integer Double)
  -- (runMeas m (dualizeTree t)) :: (Nagata Integer Double, Nagata Integer Double)
  -- w :: Double
  -- dw :: (Map Integer Double)
  let (LFConfig eps' steps' selected) = lfc in
  let (x, N w dU_dq) = runMeas m (dualizeTree q) in
  let (a, g') = random g :: (Double, g) in
  let eps = (a + 0.5) * eps' in
  let sineps = sin eps in
  let coseps = cos eps in
  let (b, g'') = random g' :: (Double, g) in
  let steps = steps' in
  let p = randomTree g'' in 
  let p' = (fmap (gradientStepP (eps/2) dU_dq) (dualizeTree p)) in  -- considering the normal prior 
  let (q_prop, p'', sites) = simpleLeapfrog2 eps coseps sineps steps m (dualizeTree q) p' (M.keys dU_dq) in
  let q_prop_primal = fmap primal q_prop in 
  let (x', N w' dU_dq') = runMeas m (dualizeTree q_prop_primal) in
  let p_prop = (fmap (gradientStepP (eps/2) dU_dq') p'') in
  let plogratio = Prelude.sum [lookupTree p i ^2| i <- sites] - Prelude.sum [primal (lookupTree p_prop i) ^2 | i <- sites] in
  let qlogratio = Prelude.sum [lookupTree q i ^2| i <- sites] - Prelude.sum [primal (lookupTree q_prop i) ^2 | i <- sites] in
  (w' - w, qlogratio/2, plogratio/2, fmap primal q_prop) 



type TreeState = (Tree (Nagata Integer Double), Tree (Nagata Integer Double),  Nagata Integer Double)

nutsKernel :: forall g a. RandomGen g => LFConfig Double -> Int -> g -> Meas (Nagata Integer Double) a -> Tree Double -> (Double, Double, Double, Tree Double)
nutsKernel lfc warmup g m q = 
  let (LFConfig eps' max_depth selected) = lfc in
  let (x, N w dU_dq) = runMeas m (dualizeTree q) in
  let (a, g') = random g :: (Double, g) in
  let epsq = (a + 0.5) * eps' in
  let (b, g'') = random g' :: (Double, g) in
  let (g1, g2) = split g'' in
  let p = randomTree g1 in 
  let epsp = getEpsp epsq in
  let treeStates = nutsTree m g2 epsq epsp max_depth 0 [(dualizeTree q, dualizeTree p, N w dU_dq)] in 
  let sites = foldr merge [] (map (\(x, y, N w dU_dq) -> M.keys dU_dq) treeStates) in
  let log_weights = if warmup == 0 then map ((\(q, p, N w dU_dq) -> w - (Prelude.sum [(primal (lookupTree p i))^2 + (primal (lookupTree q i))^2| i <- sites])/2)) treeStates else map ((\(q, p, N w dU_dq) -> w - (Prelude.sum [(primal (lookupTree q i))^2| i <- sites])/2)) treeStates in
  let normConst = logSumExp log_weights in 
  let normalizedWeights = map (\x -> exp (x - normConst)) log_weights in
  let index = if b >= Prelude.sum normalizedWeights then ((length treeStates)-1) else findIndex b 0 0 normalizedWeights in
  let (q_final, p_final, _) = treeStates!!index in
  (0, 0, 0, fmap primal q_final)

logSumExp :: (Floating a, Ord a) => [a] -> a
logSumExp [] = error "logSumExp: empty list"
logSumExp xs = 
    let m = maximum xs
    in m + log (Prelude.sum (map (\x -> exp (x - m)) xs))

findIndex :: Double -> Double -> Int -> [Double] -> Int
findIndex rand cumSum idx (w:ws)
    | cumSum + w > rand = idx
    | otherwise         = findIndex rand (cumSum + w) (idx + 1) ws
findIndex _ _ idx [] = idx


nutsTree :: forall g a. RandomGen g => Meas (Nagata Integer Double) a -> g -> Double -> Double -> Int -> Int -> [TreeState] -> [TreeState]
nutsTree m g epsq epsp max_depth depth nodeTree = 
  let (a, g') = random g :: (Double, g) in
  let dir = a > 0.5 in
  let startState = if dir then (last nodeTree) else (head nodeTree) in
  let newSubTree = buildTree m epsq epsp depth dir startState in
  let newTree = if dir then (nodeTree ++ newSubTree) else (newSubTree ++ nodeTree) in
  if ((makesUTurn (head newTree) (last newTree)) || null newSubTree || depth == max_depth -1) then newTree else nutsTree m g' epsq epsp max_depth (depth + 1) newTree

buildTree :: Meas (Nagata Integer Double) a -> Double -> Double -> Int -> Bool -> TreeState -> [TreeState]
buildTree m epsq epsp 0 dir startState = 
  let (q, p, N w dU_dq) = startState in
  let p_dir = if dir then p else (fmap (\(N x y) -> N (-x) y) p) in
  let p' = gradientPrior epsp (fmap (gradientStepP epsp dU_dq) p_dir ) q in
  let q' = gradientStepQ epsq p' q in 
  let (_,N w' dU_dq') = runMeas m q' in 
  let p'' = gradientPrior epsp (fmap (gradientStepP epsp dU_dq') p') q' in
  let p_final = if dir then p'' else (fmap (\(N x y) -> N (-x) y) p'') in
  if (isNaN w') then (trace "nan" []) else [(q', p_final, N w' dU_dq')]
buildTree m epsq epsp depth True startState = 
  let xs = buildTree m epsq epsp (depth -1) True startState in 
  let startState' = if (null xs) then startState else (last xs) in
  let ys = buildTree m epsq epsp (depth - 1) True startState' in
  let newTree = xs ++ ys in
  if (null xs || null ys) then [] else (if (makesUTurn (head newTree) (last newTree)) then [] else newTree)
buildTree m epsq epsp depth False startState = 
  let xs = buildTree m epsq epsp (depth -1) False startState in 
  let startState' = if (null xs) then startState else (head xs) in 
  let ys = buildTree m epsq epsp (depth - 1) False startState' in
  let newTree = ys ++ xs in 
  if (null xs || null ys) then [] else (if (makesUTurn (head newTree) (last newTree)) then [] else newTree)



makesUTurn :: TreeState -> TreeState -> Bool
makesUTurn leftmost rightmost = 
  let (q, p, N w dU_dq) = leftmost in 
  let (q', p', N w' dU_dq') = rightmost in
  let sites = merge (M.keys dU_dq) (M.keys dU_dq') in
  let dist = Prelude.sum [(primal (lookupTree q i) - primal (lookupTree q' i)) * (primal (lookupTree p i)) | i <- sites] in 
  let dist2 = Prelude.sum [(primal (lookupTree q i) - primal (lookupTree q' i)) * (primal (lookupTree p' i)) | i <- sites] in 
  (dist > 0 && dist2 > 0)

-- | A partial tree, used for examining finite evaluated subtrees of the working infinite
-- | random tree.
data PTree = PTree (Maybe Double) [Maybe PTree] deriving Show

type Site = [Int]
type Subst = M.Map Site Double

getSites2 :: PTree -> [Site]
getSites2 p = getSites' p []

getSites' :: PTree -> Site  -> [Site]
getSites' (PTree (Just v) ts) site = site : concat [ getSites' t (n:site)  | (n, Just t) <- zip [0..] ts ]
getSites' (PTree Nothing  ts) site = concat [ getSites' t (n:site) | (n, Just t) <- zip [0..] ts ]

-- Functions for truncating a tree.
getGCClosureData b = do c <- getBoxedClosureData b
                        case c of
                          BlackholeClosure _ n -> getGCClosureData n
                          _ -> return c

helperT :: Box -> IO PTree
helperT b = do
  c <- getGCClosureData b
  case c of
    ConstrClosure _ [n,l] [] _ _ "Tree" ->
      do  n' <- getGCClosureData n
          l' <- getGCClosureData l
          case (n',l') of
            (ConstrClosure {dataArgs = [d], name = "D#"}, ConstrClosure {name = ":"}) ->
              do  l'' <- helperB l
                  return $ PTree (Just $ unsafeCoerce d) l''
            (ThunkClosure {}, ConstrClosure {name = ":"}) ->
              do  l'' <- helperB l
                  return $ PTree Nothing l''
            (ConstrClosure {dataArgs = [d], name = "D#"}, ThunkClosure {}) ->
                  return $ PTree (Just $ unsafeCoerce d) []
            (SelectorClosure {}, ThunkClosure {}) ->
              return $ PTree Nothing []
            (SelectorClosure {}, ConstrClosure {name = ":"}) ->
              do  l'' <- helperB l
                  return $ PTree Nothing l''
            -- Both components are unevaluated thunks: nothing below this
            -- node has been forced, so no sites are recorded for it.
            (ThunkClosure {}, ThunkClosure {}) ->
              return $ PTree Nothing []
            _ -> return $ error $ "Missing case:\n" ++ show n' ++ "\n" ++ show l'
    ThunkClosure {} -> return $ PTree Nothing []

helperB :: Box -> IO [Maybe PTree]
helperB b = do
  c <- getGCClosureData b
  case c of
    ConstrClosure _ [n,l] [] _ _ ":" ->
      do  n' <- getGCClosureData n
          l' <- getGCClosureData l
          case (n',l') of
            (ConstrClosure {name = "Tree"}, ConstrClosure {name = ":"}) ->
              do  n'' <- helperT n
                  l'' <- helperB l
                  return $ Just n'' : l''
            (ConstrClosure {name = "Tree"}, ThunkClosure {}) ->
              do  n'' <- helperT n
                  return [Just n'']
            (ThunkClosure {}, ConstrClosure {name = ":"}) ->
              do  l'' <- helperB l
                  return $ Nothing : l''
            (ThunkClosure {}, ThunkClosure {}) ->
              return [] -- alternatively, Nothing : []
            _ -> return $ error $ "Missing case:\n" ++ show n' ++ "\n" ++ show l'
    ThunkClosure {} -> return []

trunc :: Tree d -> IO PTree
trunc t = helperT $ asBox t

-- | Utilities for running MH

-- | Useful function which thins out a list.
every :: Int -> [a] -> [a]
every n xs = case drop (n -1) xs of
  (y : ys) -> y : every n ys
  [] -> []
iterateNM :: Int -> (a -> IO a) -> a -> IO [a]
iterateNM 0 f a = return []
iterateNM n f a = do
  a' <- f a
  as <- iterateNM (n -1) f a'
  return $ a : as

-- | Take eagerly from a list and print the current progress.
takeWithProgress :: Int -> [a] -> IO [a]
takeWithProgress n = helper n n
  where
    helper :: Int -> Int -> [a] -> IO [a]
    helper _ i _ | i <= 0 = return []
    helper _ _ []        = return []
    helper n i ((!x):xs)    = do
      putStrLn $ "Progress: " ++ show (fromIntegral (100*(n-i)) / fromIntegral n) ++ "%"
      xs' <- helper n (i-1) xs
      return $ x : xs'

-- | Take as eagerly as possible from a list of tuples and print the current progress. 
hardTakeWithProgress :: NFData a => Int -> [a] -> IO [a]
hardTakeWithProgress n = helper n n
  where
    helper :: NFData a =>  Int -> Int -> [a] -> IO [a]
    helper _ i _ | i <= 0 = return []
    helper _ _ []        = return []
    helper n i (x:xs)    = do
      putStrLn $ x `deepseq` ("Progress: " ++ show (fromIntegral (100*(n-i)) / fromIntegral n) ++ "%")
      xs' <- helper n (i-1) xs
      return $ x : xs'

takeEager :: Int -> [a] -> [a]
takeEager n = helper n n
  where
    helper :: Int -> Int -> [a] -> [a]
    helper _ i _ | i <= 0 = []
    helper _ _ []        = []
    helper n i ((!x):xs) = x : helper n (i-1) xs

takeEveryDrop :: Int -> Int -> Int -> [a] -> [a]
takeEveryDrop nTake nEvery nDrop stream = 
  take nTake $ every nEvery $ drop nDrop stream

takeEagerEveryDrop :: Int -> Int -> Int -> [a] -> [a]
takeEagerEveryDrop nTake nEvery nDrop stream = 
  takeEager nTake $ every nEvery $ drop nDrop stream

takeProgressEveryDrop :: Int -> Int -> Int -> [a] -> IO [a]
takeProgressEveryDrop nTake nEvery nDrop stream = 
  takeWithProgress nTake $ every nEvery $ drop nDrop stream

maxWeightElement :: Ord w => [(a, w)] -> a
maxWeightElement aws =
  let maxw = maximum $ map snd aws
      (Just a) = L.lookup maxw $ map (\(a, w) -> (w, a)) aws in
  a

maxWeightPair :: Ord w => [(a, w)] -> (a, w)
maxWeightPair aws =
  let maxw = maximum $ map snd aws
      (Just a) = L.lookup maxw $ map (\(a, w) -> (w, a)) aws in
  (a, maxw)

normalLogPdf :: Floating d => d -> d -> d -> d
normalLogPdf m s x = let x' = (x - m)/s in negate (x' * x') / 2 - (log (sqrt (2 * pi)*s))
