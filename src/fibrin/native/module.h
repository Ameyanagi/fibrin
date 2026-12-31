#ifndef FIBRIN_MODULE_H
#define FIBRIN_MODULE_H
#include "frame.h"
#include <stddef.h>
#if PY_VERSION_HEX < 0x030c0000
#include <structmember.h>
#define Py_T_PYSSIZET T_PYSSIZET
#define Py_READONLY READONLY
#endif

/* The 3.11 stable ABI predates managed weak references. These special
 * members tell the type constructor where the two optional pointers live. */
#define FB_WEAKREF_MEMBER                                                                          \
    {"__weaklistoffset__", Py_T_PYSSIZET, offsetof(FbInstance, weakrefs), Py_READONLY, NULL}
#define FB_DICT_MEMBER                                                                             \
    {"__dictoffset__", Py_T_PYSSIZET, offsetof(FbInstance, dict), Py_READONLY, NULL}

typedef enum { FB_POS_ONLY, FB_NORMAL, FB_KW_ONLY, FB_VARARGS, FB_VARKW } FbKind;

typedef struct {
    const char *name;
    FbKind kind;
    bool required;
} FbParam;

typedef struct {
    const char *name;
    FbEntry entry;
    size_t count;
    const FbParam *params;
} FbCall;

typedef struct {
    const char *name;
    PyType_Spec *spec;
    FbDrop drop;
    const char *members;
    const char *doc;
    bool int_enum;
    PyMethodDef *statics;
    FbCreate create;
    const char *match_args;
} FbTypeSpec;

typedef struct {
    const char *name;
    const char *base;
    const char *doc;
} FbException;

typedef struct {
    const char *name;
    const FbCall *call;
    int owner;
} FbConstant;

typedef struct {
    const FbTypeSpec *types;
    size_t type_count;
    const FbException *exceptions;
    const FbConstant *constants;
    const FbCall *init;
    const char *version;
} FbModule;

void fb_instance_dealloc(PyObject *self);
int fb_instance_traverse(PyObject *self, visitproc visit, void *arg);
int fb_instance_clear(PyObject *self);
int fb_module_exec(PyObject *m, const FbModule *module);
int fb_module_traverse(PyObject *module, visitproc visit, void *arg);
int fb_module_clear(PyObject *module);
void fb_module_free(void *module);
PyObject *fb_invoke(const FbCall *call, PyObject *module, PyObject *self, PyObject *requested_type,
                    PyObject *args, PyObject *kwargs);
PyObject *fb_owner(PyTypeObject *type, PyModuleDef *def);
PyObject *fb_async(PyMethodDef *sync, PyObject *self, PyObject *args, PyObject *kwargs);
PyObject *fb_method(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *args,
                    PyObject *kwargs);
PyObject *fb_method_one(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *arg);
int fb_method_set(const FbCall *call, PyModuleDef *def, PyObject *self, PyObject *key,
                  PyObject *value);
PyObject *fb_binary(PyModuleDef *def, size_t tag, const FbCall *left, const FbCall *right,
                    PyObject *a, PyObject *b, PyObject *modulus);
PyObject *fb_comparison(PyModuleDef *def, const FbCall *const *calls, PyObject *a, PyObject *b,
                        int op);
Py_ssize_t fb_length(PyObject *value);
int fb_boolean(PyObject *value);
Py_hash_t fb_hash(PyObject *value);

#define FB_METHOD(name, fn, flags, doc)                                                            \
    {name, (PyCFunction)(void (*)(void))(fn), (flags) | METH_VARARGS | METH_KEYWORDS, doc}
#endif
