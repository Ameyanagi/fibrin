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

static int start(void) {
    PyObject *module = PyImport_AddModule("__main__");
    if (!module) return -1;
    PyObject *file = PyUnicode_DecodeFSDefault(FB_SCRIPT);
    if (!file) return -1;
    int rc = PyObject_SetAttrString(module, "__file__", file);
    Py_DECREF(file);
    if (rc < 0) return -1;
    PyObject *path = PySys_GetObject("path");
    PyObject *flags = PySys_GetObject("flags");
    PyObject *safe = flags ? PyObject_GetAttrString(flags, "safe_path") : NULL;
    if (!safe) return -1;
    int safe_path = PyObject_IsTrue(safe);
    Py_DECREF(safe);
    if (safe_path < 0) return -1;
    if (!safe_path && path) {
        PyObject *dir = PyUnicode_DecodeFSDefault(FB_SCRIPT_DIR);
        if (!dir) return -1;
        rc = PyList_Insert(path, 0, dir);
        Py_DECREF(dir);
        if (rc < 0) return -1;
    }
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
