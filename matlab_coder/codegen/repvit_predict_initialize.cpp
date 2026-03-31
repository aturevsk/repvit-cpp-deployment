//
// Prerelease License - for engineering feedback and testing purposes
// only. Not for sale.
// File: repvit_predict_initialize.cpp
//
// MATLAB Coder version            : 26.1
// C/C++ source code generated on  : 31-Mar-2026 13:38:20
//

// Include Files
#include "repvit_predict_initialize.h"
#include "repvit_predict_data.h"
#include "rt_nonfinite.h"
#include "omp.h"

// Function Definitions
//
// Arguments    : void
// Return Type  : void
//
void repvit_predict_initialize()
{
  omp_init_nest_lock(&repvit_predict_nestLockGlobal);
  isInitialized_repvit_predict = true;
}

//
// File trailer for repvit_predict_initialize.cpp
//
// [EOF]
//
