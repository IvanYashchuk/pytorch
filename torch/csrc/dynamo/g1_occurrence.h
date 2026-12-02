#pragma once

#include <Python.h>
#include <stdbool.h>
#include <stdint.h>

#if defined(THP_DYNAMO_NATIVE_G1_OCCURRENCE) && defined(__linux__) && \
    defined(__x86_64__) && PY_VERSION_HEX == 0x030f02f0 && \
    !defined(Py_GIL_DISABLED) && !defined(Py_DEBUG)
#define THP_DYNAMO_G1_OCCURRENCE_ENABLED

typedef struct G1Selection {
  uint64_t serial;
  int64_t bucket;
  PyObject* guard_manager;
  PyObject* compile_id;
  void* root_manager;
} G1Selection;

#ifdef __cplusplus
extern "C" {
#endif

bool g1_occurrence_requested(PyThreadState* tstate, PyCodeObject* source);
bool g1_occurrence_hooks_clear(PyCodeObject* code);
void g1_occurrence_note_guard_error(void);

// Returns zero when there is no exact installed entry. All pointers are
// borrowed only for this call, while the caller holds the GIL.
uint64_t g1_installed_generation(
    PyCodeObject* source,
    PyCodeObject* guarded,
    int64_t bucket,
    PyObject* manager,
    PyObject* compile_id,
    const G1Selection* selected);

#ifdef __cplusplus
}
#endif
#endif
