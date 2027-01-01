/* A standalone Blood program owns the interpreter. It uses the same checked
 * object frames as extension calls, with __main__ as the default namespace. */
#include "frame.h"
#include "fibrin_host.h"

static void initialize(int argc, char **argv) {
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, FB_PYTHON);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.executable, FB_PYTHON);
    if (!PyStatus_Exception(status)) {
        argv[0] = (char *)FB_SCRIPT;
        status = PyConfig_SetBytesArgv(&config, argc, argv);
    }
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
}

static int script_path(void) {
    PyObject *sys = PyImport_ImportModule("sys");
    if (!sys) return -1;
    PyObject *flags = PyObject_GetAttrString(sys, "flags");
    PyObject *safe = flags ? PyObject_GetAttrString(flags, "safe_path") : NULL;
    Py_XDECREF(flags);
    int skip = safe ? PyObject_IsTrue(safe) : -1;
    Py_XDECREF(safe);
    PyObject *path = skip == 0 ? PyObject_GetAttrString(sys, "path") : NULL;
    Py_DECREF(sys);
    if (!path) return skip > 0 ? 0 : -1;
    PyObject *dir = PyUnicode_DecodeFSDefault(FB_SCRIPT_DIR);
    int rc = dir ? PyList_Insert(path, 0, dir) : -1;
    Py_XDECREF(dir);
    Py_DECREF(path);
    return rc;
}

static int run(PyObject *module) {
    PyObject *file = PyUnicode_DecodeFSDefault(FB_SCRIPT);
    if (!file) return -1;
    int rc = PyObject_SetAttrString(module, "__file__", file);
    Py_DECREF(file);
    if (rc < 0 || script_path() < 0) return -1;
    FbFrame frame;
    if (fb_begin(&frame, module, NULL) < 0) return -1;
    PyObject *result = fb_finish(&frame, fb_main());
    if (!result) return -1;
    long code = PyLong_AsLong(result);
    Py_DECREF(result);
    if (code < 0 || code > 255) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "exit code must fit 0..255");
        return -1;
    }
    return (int)code;
}

static int start(void) {
    /* Python callbacks may remove or replace sys.modules["__main__"].
     * Keep the frame's default namespace alive independently. */
#if PY_VERSION_HEX >= 0x030d0000
    PyObject *module = PyImport_AddModuleRef("__main__");
#else
    PyObject *module = Py_XNewRef(PyImport_AddModule("__main__"));
#endif
    if (!module) return -1;
    int code = run(module);
    Py_DECREF(module);
    return code;
}

int main(int argc, char **argv) {
    initialize(argc, argv);
    int code = start();
    if (code < 0) {
        PyErr_PrintEx(0);
        code = 1;
    }
    if (Py_FinalizeEx() < 0 && code == 0) code = 120;
    return code;
}
