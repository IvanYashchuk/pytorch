// Included by eval_frame.c for the opt-in GIL CPython 3.15.2 build.

enum G1Field {
  G1_SOURCE, G1_CODE, G1_BUCKET, G1_SERIAL, G1_MANAGER, G1_COMPILE_ID,
  G1_GLOBALS, G1_NAME, G1_ORIGINAL_NAME, G1_THUNK, G1_THUNK_CODE,
  G1_EXECUTE, G1_EXECUTE_CODE, G1_LATE, G1_LATE_CODE, G1_FN_INDEX, G1_PC,
  G1_FIELDS
};

typedef struct {
  PyThreadState* tstate;
  PyCodeObject* source;
  PyCodeObject* guarded;
  THP_EVAL_API_FRAME_OBJECT* shadow;
  PyFunctionObject* synthetic;
  const G1Selection* selection;
  uint64_t guard_error_epoch;
  PyObject* site;
  PyObject* request;
  THP_EVAL_API_FRAME_OBJECT* execute;
  THP_EVAL_API_FRAME_OBJECT* thunk;
  bool entered;
} G1Activation;

static _Thread_local G1Activation* g1_active;
static _Thread_local PyThreadState* g1_thread;
static _Thread_local uint64_t g1_thread_id;
static _Thread_local PyObject* g1_source;

// A callback can run while older shadow activations are suspended.
static _Thread_local uint64_t g1_guard_error_epoch;

static bool g1_error_epoch_is_current(uint64_t observed) {
  return g1_guard_error_epoch != UINT64_MAX && observed == g1_guard_error_epoch;
}

void g1_occurrence_note_guard_error(void) {
  if (g1_guard_error_epoch != UINT64_MAX) {
    ++g1_guard_error_epoch;
  }
}

static void g1_retire(G1Activation* active) {
  Py_CLEAR(active->site);
  Py_CLEAR(active->request);
}

bool g1_occurrence_requested(PyThreadState* tstate, PyCodeObject* source) {
  return g1_source == (PyObject*)source && g1_thread == tstate &&
      g1_thread_id == PyThreadState_GetID(tstate);
}

static PyObject* set_g1_source_py(PyObject* module, PyObject* source) {
  PyThreadState* tstate = PyThreadState_Get();
  if ((!Py_IsNone(source) && !PyCode_Check(source)) ||
      PyThreadState_GetInterpreter(tstate) != PyInterpreterState_Main()) {
    PyErr_SetString(PyExc_TypeError, "expected code or None in the main interpreter");
    return NULL;
  }
  PyObject* previous = g1_thread == tstate &&
          g1_thread_id == PyThreadState_GetID(tstate) && g1_source != NULL
      ? Py_NewRef(g1_source)
      : Py_NewRef(Py_None);
  if (g1_active != NULL) {
    // A new request cannot reuse a mark already made in this frame.
    g1_active->entered = true;
    g1_retire(g1_active);
  }
  PyObject* old_source = g1_source;
  g1_source = Py_IsNone(source) ? NULL : Py_NewRef(source);
  g1_thread = g1_source == NULL ? NULL : tstate;
  g1_thread_id = g1_source == NULL ? 0 : PyThreadState_GetID(tstate);
  Py_XDECREF(old_source);
  return previous;
}

static PyObject* g1_generation_py(PyObject* module, PyObject* args) {
  PyObject *source, *guarded, *manager, *compile_id;
  long long bucket;
  if (!PyArg_ParseTuple(args, "OOLOO", &source, &guarded, &bucket, &manager, &compile_id)) {
    return NULL;
  }
  if (!PyCode_Check(source) || !PyCode_Check(guarded)) {
    PyErr_SetString(PyExc_TypeError, "expected source and guarded code");
    return NULL;
  }
  uint64_t generation = g1_installed_generation(
      (PyCodeObject*)source, (PyCodeObject*)guarded, bucket, manager, compile_id, NULL);
  if (generation == 0) {
    Py_RETURN_NONE;
  }
  return PyLong_FromUnsignedLongLong(generation);
}

static THP_EVAL_API_FRAME_OBJECT* g1_parent(THP_EVAL_API_FRAME_OBJECT* frame) {
  THP_EVAL_API_FRAME_OBJECT* caller = frame->previous;
  if (caller != NULL && caller->owner == FRAME_OWNED_BY_INTERPRETER &&
      PyStackRef_IsNone(caller->f_executable) && caller->return_offset == 0 &&
      caller->instr_ptr == _Py_INTERPRETER_TRAMPOLINE_INSTRUCTIONS_PTR + 1) {
    caller = caller->previous;
  }
  return caller;
}

static bool g1_live_frame(THP_EVAL_API_FRAME_OBJECT* frame) {
  return frame != NULL && frame->owner == FRAME_OWNED_BY_THREAD &&
      frame->instr_ptr != NULL && !PyStackRef_IsNull(frame->f_executable) &&
      PyCode_Check(PyStackRef_AsPyObjectBorrow(frame->f_executable)) &&
      !PyStackRef_IsNull(frame->f_funcobj) && !_PyFrame_IsIncomplete(frame);
}

static bool g1_function_frame(
    THP_EVAL_API_FRAME_OBJECT* frame, PyObject* function, PyObject* code) {
  return g1_live_frame(frame) && PyFunction_Check(function) &&
      PyStackRef_AsPyObjectBorrow(frame->f_funcobj) == function &&
      (PyObject*)F_CODE(frame) == code && PyFunction_GetCode(function) == code;
}

static bool g1_exact_binding(PyObject* dictionary, PyObject* name, PyObject* expected) {
  if (dictionary == NULL || !PyDict_CheckExact(dictionary) || !PyUnicode_CheckExact(name)) {
    return false;
  }
  Py_ssize_t position = 0;
  PyObject* key;
  while (PyDict_Next(dictionary, &position, &key, NULL)) {
    if (!PyUnicode_CheckExact(key)) {
      return false;
    }
  }
  return PyDict_GetItemWithError(dictionary, name) == expected;
}

static bool g1_scope_current(G1Activation* active, PyThreadState* tstate) {
  return active != NULL && active->tstate == tstate && tstate->tracing == 0 &&
      g1_error_epoch_is_current(active->guard_error_epoch) &&
      g1_occurrence_requested(tstate, active->source) &&
      !get_skip_guard_eval_unsafe() && g1_occurrence_hooks_clear(active->guarded) &&
      get_current_isolate_recompiles_id() == active->selection->bucket;
}

#define G1_ITEM(site, field) PyTuple_GET_ITEM((site), (field))

static bool g1_shadow_matches(
    G1Activation* active, THP_EVAL_API_FRAME_OBJECT* shadow, PyObject* site) {
  return shadow == active->shadow && g1_live_frame(shadow) &&
      FUNC(shadow) == active->synthetic && F_CODE(shadow) == active->guarded &&
      PyFunction_GetCode((PyObject*)active->synthetic) == (PyObject*)active->guarded &&
      PyLong_CheckExact(G1_ITEM(site, G1_PC)) &&
      (long)(_PyInterpreterFrame_LASTI(shadow) * (int)sizeof(_Py_CODEUNIT)) ==
          PyLong_AsLong(G1_ITEM(site, G1_PC));
}

static bool g1_site_matches(G1Activation* active, PyObject* site) {
  if (!PyTuple_CheckExact(site) || PyTuple_GET_SIZE(site) != G1_FIELDS ||
      !PyLong_CheckExact(G1_ITEM(site, G1_BUCKET)) ||
      !PyLong_CheckExact(G1_ITEM(site, G1_SERIAL))) {
    return false;
  }
  return G1_ITEM(site, G1_SOURCE) == (PyObject*)active->source &&
      G1_ITEM(site, G1_CODE) == (PyObject*)active->guarded &&
      G1_ITEM(site, G1_MANAGER) == active->selection->guard_manager &&
      G1_ITEM(site, G1_COMPILE_ID) == active->selection->compile_id &&
      PyLong_AsLongLong(G1_ITEM(site, G1_BUCKET)) == active->selection->bucket &&
      PyLong_AsUnsignedLongLong(G1_ITEM(site, G1_SERIAL)) == active->selection->serial;
}

static PyObject* g1_enter_py(PyObject* module, PyObject* args) {
  PyObject *site, *request;
  if (!PyArg_UnpackTuple(args, "_g1_enter", 2, 2, &site, &request)) {
    return NULL;
  }
  PyThreadState* tstate = PyThreadState_Get();
  G1Activation* active = g1_active;
  if (!g1_scope_current(active, tstate) || active->entered ||
      !g1_site_matches(active, site)) {
    if (PyErr_Occurred()) {
      return NULL;
    }
    Py_RETURN_FALSE;
  }
  THP_EVAL_API_FRAME_OBJECT* execute = tstate->current_frame;
  if (!g1_function_frame(execute, G1_ITEM(site, G1_EXECUTE), G1_ITEM(site, G1_EXECUTE_CODE))) {
    Py_RETURN_FALSE;
  }
  THP_EVAL_API_FRAME_OBJECT* thunk = g1_parent(execute);
  PyObject* wrapper = G1_ITEM(site, G1_THUNK);
  if (!g1_function_frame(thunk, wrapper, G1_ITEM(site, G1_THUNK_CODE))) {
    Py_RETURN_FALSE;
  }
  THP_EVAL_API_FRAME_OBJECT* shadow = g1_parent(thunk);
  if (!g1_shadow_matches(active, shadow, site)) {
    if (PyErr_Occurred()) {
      return NULL;
    }
    Py_RETURN_FALSE;
  }
  active->entered = true;
  PyObject* globals = G1_ITEM(site, G1_GLOBALS);
  if (shadow->f_globals != globals ||
      !g1_exact_binding(globals, G1_ITEM(site, G1_NAME), wrapper) ||
      !g1_exact_binding(((PyFunctionObject*)wrapper)->func_dict,
                        G1_ITEM(site, G1_ORIGINAL_NAME), G1_ITEM(site, G1_EXECUTE)) ||
      !PyLong_CheckExact(G1_ITEM(site, G1_FN_INDEX))) {
    if (PyErr_Occurred()) {
      return NULL;
    }
    Py_RETURN_FALSE;
  }
  long free_index = PyLong_AsLong(G1_ITEM(site, G1_FN_INDEX));
  if (PyErr_Occurred()) {
    return NULL;
  }
  PyCodeObject* code = F_CODE(thunk);
  int free_count = code->co_nfreevars;
  if (free_index < 0 || free_index >= free_count) {
    Py_RETURN_FALSE;
  }
  int slot = code->co_nlocalsplus - free_count + (int)free_index;
  if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(code->co_localsplusnames, slot), "fn") != 0) {
    if (PyErr_Occurred()) {
      return NULL;
    }
    Py_RETURN_FALSE;
  }
  _PyStackRef live = thunk->localsplus[slot];
  if (PyStackRef_IsNull(live)) {
    Py_RETURN_FALSE;
  }
  PyObject* cell = PyStackRef_AsPyObjectBorrow(live);
  if (!PyCell_Check(cell) || PyCell_GET(cell) != G1_ITEM(site, G1_EXECUTE)) {
    Py_RETURN_FALSE;
  }
  active->site = Py_NewRef(site);
  active->request = Py_NewRef(request);
  active->execute = execute;
  active->thunk = thunk;
  Py_RETURN_TRUE;
}

static PyObject* g1_finish(PyObject* args, bool discard) {
  PyObject *site, *request;
  if (!PyArg_UnpackTuple(args, "_g1_finish", 2, 2, &site, &request)) {
    return NULL;
  }
  PyThreadState* tstate = PyThreadState_Get();
  G1Activation* active = g1_active;
  if (active == NULL || active->tstate != tstate ||
      active->site != site || active->request != request) {
    Py_RETURN_FALSE;
  }
  THP_EVAL_API_FRAME_OBJECT* execute = tstate->current_frame;
  if (!discard || execute != active->execute) {
    if (!g1_function_frame(execute, G1_ITEM(site, G1_LATE), G1_ITEM(site, G1_LATE_CODE))) {
      Py_RETURN_FALSE;
    }
    execute = g1_parent(execute);
  }
  if (execute != active->execute || g1_parent(execute) != active->thunk ||
      g1_parent(active->thunk) != active->shadow) {
    Py_RETURN_FALSE;
  }
  bool accepted = !discard && g1_scope_current(active, tstate) &&
      g1_function_frame(execute, G1_ITEM(site, G1_EXECUTE), G1_ITEM(site, G1_EXECUTE_CODE)) &&
      g1_function_frame(active->thunk, G1_ITEM(site, G1_THUNK), G1_ITEM(site, G1_THUNK_CODE)) &&
      g1_shadow_matches(active, active->shadow, site) &&
      g1_installed_generation(active->source, active->guarded,
                              active->selection->bucket, active->selection->guard_manager,
                              active->selection->compile_id, active->selection) != 0;
  g1_retire(active);
  if (PyErr_Occurred()) {
    return NULL;
  }
  return PyBool_FromLong(accepted);
}

static PyObject* g1_consume_py(PyObject* module, PyObject* args) {
  return g1_finish(args, false);
}

static PyObject* g1_discard_py(PyObject* module, PyObject* args) {
  return g1_finish(args, true);
}

#undef G1_ITEM
