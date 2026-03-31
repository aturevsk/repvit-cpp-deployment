//
// Prerelease License - for engineering feedback and testing purposes
// only. Not for sale.
// File: repvit_predict_terminate.cpp
//
// MATLAB Coder version            : 26.1
// C/C++ source code generated on  : 31-Mar-2026 13:38:20
//

// Include Files
#include "repvit_predict_terminate.h"
#include "repvit_predict_data.h"
#include "rt_nonfinite.h"
#include "omp.h"

// Function Definitions
//
// Arguments    : void
// Return Type  : void
//
void repvit_predict_terminate()
{
  omp_destroy_nest_lock(&repvit_predict_nestLockGlobal);
  isInitialized_repvit_predict = false;
}

//
// File trailer for repvit_predict_terminate.cpp
//
// [EOF]
//
