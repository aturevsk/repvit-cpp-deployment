//
// Prerelease License - for engineering feedback and testing purposes
// only. Not for sale.
// File: main.cpp
//
// MATLAB Coder version            : 26.1
// C/C++ source code generated on  : 31-Mar-2026 13:38:20
//

/*************************************************************************/
/* This automatically generated example C++ main file shows how to call  */
/* entry-point functions that MATLAB Coder generated. You must customize */
/* this file for your application. Do not modify this file directly.     */
/* Instead, make a copy of this file, modify it, and integrate it into   */
/* your development environment.                                         */
/*                                                                       */
/* This file initializes entry-point function arguments to a default     */
/* size and value before calling the entry-point functions. It does      */
/* not store or use any values returned from the entry-point functions.  */
/* If necessary, it does pre-allocate memory for returned values.        */
/* You can use this file as a starting point for a main function that    */
/* you can deploy in your application.                                   */
/*                                                                       */
/* After you copy the file, and before you deploy it, you must make the  */
/* following changes:                                                    */
/* * For variable-size function arguments, change the example sizes to   */
/* the sizes that your application requires.                             */
/* * Change the example values of function arguments to the values that  */
/* your application requires.                                            */
/* * If the entry-point functions return values, store these values or   */
/* otherwise use them as required by your application.                   */
/*                                                                       */
/*************************************************************************/

// Include Files
#include "main.h"
#include "repvit_predict.h"
#include "repvit_predict_initialize.h"
#include "repvit_predict_terminate.h"
#include "rt_nonfinite.h"

// Function Declarations
static void argInit_1x3x224x224_real32_T(float result[150528]);

static float argInit_real32_T();

// Function Definitions
//
// Arguments    : float result[150528]
// Return Type  : void
//
static void argInit_1x3x224x224_real32_T(float result[150528])
{
  // Loop over the array to initialize each element.
  for (int idx1{0}; idx1 < 3; idx1++) {
    for (int idx2{0}; idx2 < 224; idx2++) {
      for (int idx3{0}; idx3 < 224; idx3++) {
        // Set the value of the array element.
        // Change this value to the value that the application requires.
        result[(idx1 + 3 * idx2) + 672 * idx3] = argInit_real32_T();
      }
    }
  }
}

//
// Arguments    : void
// Return Type  : float
//
static float argInit_real32_T()
{
  return 0.0F;
}

//
// Arguments    : int argc
//                char **argv
// Return Type  : int
//
int main(int, char **)
{
  // Initialize the application.
  // You do not need to do this more than one time.
  repvit_predict_initialize();
  // Invoke the entry-point functions.
  // You can call entry-point functions multiple times.
  main_repvit_predict();
  // Terminate the application.
  // You do not need to do this more than one time.
  repvit_predict_terminate();
  return 0;
}

//
// Arguments    : void
// Return Type  : void
//
void main_repvit_predict()
{
  static float fv[150528];
  float out[1000];
  // Initialize function 'repvit_predict' input arguments.
  // Initialize function input argument 'in'.
  // Call the entry-point 'repvit_predict'.
  argInit_1x3x224x224_real32_T(fv);
  repvit_predict(fv, out);
}

//
// File trailer for main.cpp
//
// [EOF]
//
