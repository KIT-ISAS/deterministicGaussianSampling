#ifndef GM_TO_DIRAC_SHORT_TPP
#define GM_TO_DIRAC_SHORT_TPP

#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_expint.h>

// #define USE_CACHE_MANAGER

/**
 * @brief log P(b), P(b) = prod_k (2b^2 / (sigma_k^2 + 2b^2))^(1/2)
 *
 */
inline double gm_to_dirac_short_log_prefactor(
    const GMToDiracBaseOptimizationParams* params, double twoBSqrd) {
  double logP = 0.00;
  for (size_t g = 0; g < params->groupVariance.size(); ++g)
    logP -= params->groupHalfSize[g] *
            std::log1p(params->groupVariance[g] / twoBSqrd);
  return logP;
}

/**
 * @brief Ei(x) for x < 0; 0 for x < -700, where GSL would underflow
 *
 */
inline double gm_to_dirac_short_ei(double x) {
  if (!(x < 0.00) || x < -700.00) return 0.00;
  gsl_sf_result result;
  if (gsl_sf_expint_Ei_e(x, &result) != GSL_SUCCESS) return 0.00;
  return result.val;
}

template <typename T>
double gm_to_dirac_short<T>::calculateP2(double b, void* params) {
  GMToDiracConstWeightOptimizationParams* optiParams =
      static_cast<GMToDiracConstWeightOptimizationParams*>(params);
  const size_t L = optiParams->L;
  const size_t G = optiParams->groupVariance.size();
  const gsl_vector* wX = optiParams->wX;
  const double* groupVariance = optiParams->groupVariance.data();
  const double* groupSqrdNorm = optiParams->groupSqrdNorm.data();

  if (!(b > 0.00)) return 0.00;  // P(0) = 0
  const double twoBSqrd = 2.00 * b * b;
  const double prefactor =
      b * std::exp(gm_to_dirac_short_log_prefactor(optiParams, twoBSqrd));

  double sum = 0.00;
  for (size_t i = 0; i < L; i++) {
    double innerSum = 0.00;
    for (size_t g = 0; g < G; g++)
      innerSum += groupSqrdNorm[i * G + g] / (groupVariance[g] + twoBSqrd);
    sum += wX->data[i] * std::expm1(-0.5 * innerSum);
  }

  return prefactor * sum;
}

template <typename T>
double gm_to_dirac_short<T>::calculateGradP2(double b, void* params) {
  GMToDiracConstWeightOptimizationParams* optiParams =
      static_cast<GMToDiracConstWeightOptimizationParams*>(params);
  const size_t G = optiParams->groupVariance.size();
  const double* groupVariance = optiParams->groupVariance.data();

  GMToDiracIntegrationParams* integrationParams = optiParams->integrationParams;
  int tid = omp_get_thread_num();
  const size_t xi = integrationParams->xi[tid];
  const size_t eta = integrationParams->eta[tid];
  const double* groupSqrdNorm = optiParams->groupSqrdNorm.data() + xi * G;

  if (!(b > 0.00)) return 0.00;  // P(0) = 0
  const double twoBSqrd = 2.00 * b * b;

  double innerSum = 0.00;
  for (size_t g = 0; g < G; g++)
    innerSum += groupSqrdNorm[g] / (groupVariance[g] + twoBSqrd);

  return 2.00 * b / (optiParams->covDiagSqrd->data[eta] + twoBSqrd) *
         std::exp(gm_to_dirac_short_log_prefactor(optiParams, twoBSqrd) -
                  0.5 * innerSum);
}

template <typename T>
void gm_to_dirac_short<T>::calculateD2(
    const gsl_vector* x, GMToDiracConstWeightOptimizationParams* params,
    double* f, gsl_vector* grad) {
  const size_t L = params->L;
  const size_t N = params->N;
  const gsl_vector* wX = params->wX;
  const GslQuadratureAdaptiveGaussKronrod* integrationUtils =
      params->gaussKronrod;
  params->integrationParams->reset(x);
  params->updateGroupSqrdNorms(x);

  double result = 0.00;
  double abserr = 0.00;

  if (f) {
    integrationUtils->integrate(calculateP2, params, 0, (double)(params->bMax),
                                &result, &abserr);
    *f += -2.00 * result;
  }

  if (grad) {
    // the integrand depends on k only through covDiagSqrd[k]
#pragma omp parallel for
    for (size_t i = 0; i < L; i++) {
      for (const std::vector<size_t>& group : params->varianceGroups) {
        double localResult = 0.00;
        double localAbserr = 0.00;
        int tid = omp_get_thread_num();
        params->integrationParams->xi[tid] = i;
        params->integrationParams->eta[tid] = group.front();
        integrationUtils->integrate(calculateGradP2, params, 0,
                                    (double)(params->bMax), &localResult,
                                    &localAbserr);
        for (size_t k : group)
          grad->data[i * N + k] +=
              wX->data[i] * x->data[i * N + k] * localResult;
      }
    }
  }
}

template <typename T>
inline void gm_to_dirac_short<T>::calculateD3(
    const gsl_vector* x, GMToDiracConstWeightOptimizationParams* params,
    double* f, gsl_vector* grad) {
  const size_t N = params->N;
  const size_t L = params->L;
  const gsl_vector* wX = params->wX;
  const double bMax = static_cast<double>(params->bMax);
  const double fourBMaxSqrd = 4.00 * bMax * bMax;
  gsl_vector* localDist = params->vecN;
  const double cB = params->cB;
  (void)cB;

  const int numThreads = omp_get_max_threads();
  std::vector<double> d3((size_t)numThreads, 0.00);

  for (size_t i = 0; i < L; i++) {
    const int tid = omp_get_thread_num();
    const double wXi = wX->data[i];
    for (size_t j = 0; j < L; j++) {
      const double wXiwXj = wXi * wX->data[j];
      double localDistSq = 0.00;
      if (i == j) {
        continue;  // constant-only contribution
      }
      for (size_t k = 0; k < N; k++) {
        localDist->data[k] = x->data[i * N + k] - x->data[j * N + k];
        localDistSq += localDist->data[k] * localDist->data[k];
      }
      if (localDistSq <= 0.0) {
        continue;  // coincident points: constant-only contribution
      }
      const double z = -localDistSq / fourBMaxSqrd;
      const double ei = gm_to_dirac_short_ei(z);
      if (f) {
        d3[(size_t)tid] += wXiwXj * (0.50 * bMax * bMax * std::expm1(z) +
                                     0.125 * localDistSq * ei);
      }
      if (grad) {
        const double constFactor = 0.50 * wXiwXj * ei;
        for (size_t k = 0; k < N; ++k) {
          grad->data[i * N + k] += constFactor * localDist->data[k];
        }
      }
    }
  }
  if (f) {
    for (size_t i = 0; i < (size_t)numThreads; ++i) {
      *f += d3[i];
    }
  }
}

template <typename T>
inline double gm_to_dirac_short<T>::constantOffset(
    const GMToDiracConstWeightOptimizationParams* params) {
  const double bMax = static_cast<double>(params->bMax);
  double w = 0.00;
  for (size_t i = 0; i < params->L; ++i)
    w += params->wX->data[i];

  return -2.00 * w * params->scaledD1 + 0.5 * bMax * bMax * w * w;
}

template <typename T>
inline void gm_to_dirac_short<T>::correctMean(gsl_vector* x,
                                              const gsl_vector* wX, size_t L,
                                              size_t N) {
  std::vector<double> mean(N, 0.00);
  for (size_t i = 0; i < L; ++i) {
    const double wXi = wX->data[i];
    for (size_t k = 0; k < N; ++k) {
      mean[k] += wXi * x->data[i * N + k];
    }
  }
  for (size_t i = 0; i < L; i++) {
    for (size_t k = 0; k < N; k++) {
      x->data[i * N + k] -= mean[k];
    }
  }
}

#endif  // GM_TO_DIRAC_SHORT_TPP