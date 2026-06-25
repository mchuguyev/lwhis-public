#define PY_SSIZE_T_CLEAN

#include <Python.h>
#include <mach-o/dyld.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef LWHIS_PYTHON_HOME
#define LWHIS_PYTHON_HOME "/opt/homebrew/opt/python@3.12/Frameworks/Python.framework/Versions/3.12"
#endif

#ifndef LWHIS_PYTHON_VERSION
#define LWHIS_PYTHON_VERSION "3.12"
#endif

#ifndef LWHIS_ENTRYPOINT
#define LWHIS_ENTRYPOINT "app.py"
#endif

static int parent_dir(char *path) {
    char *slash = strrchr(path, '/');
    if (slash == NULL || slash == path) {
        return -1;
    }
    *slash = '\0';
    return 0;
}

static int append_path(char *buffer, size_t size, const char *a, const char *b) {
    int written = snprintf(buffer, size, "%s/%s", a, b);
    return written > 0 && (size_t)written < size ? 0 : -1;
}

static int is_finder_process_serial_arg(const char *arg) {
    return arg != NULL && strncmp(arg, "-psn_", 5) == 0;
}

static wchar_t *decode_locale_or_exit(const char *value) {
    wchar_t *decoded = Py_DecodeLocale(value, NULL);
    if (decoded == NULL) {
        fprintf(stderr, "LWhis launcher: failed to decode path: %s\n", value);
        exit(1);
    }
    return decoded;
}

static void append_wide_path(PyConfig *config, const char *path) {
    wchar_t *wide = decode_locale_or_exit(path);
    PyStatus status = PyWideStringList_Append(&config->module_search_paths, wide);
    PyMem_RawFree(wide);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }
}

static void set_wide_string(PyConfig *config, wchar_t **target, const char *value) {
    wchar_t *wide = decode_locale_or_exit(value);
    PyStatus status = PyConfig_SetString(config, target, wide);
    PyMem_RawFree(wide);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }
}

int main(int argc, char **argv) {
    char executable_path[PATH_MAX];
    uint32_t executable_size = sizeof(executable_path);
    if (_NSGetExecutablePath(executable_path, &executable_size) != 0) {
        fprintf(stderr, "LWhis launcher: executable path is too long\n");
        return 1;
    }

    char real_executable[PATH_MAX];
    if (realpath(executable_path, real_executable) == NULL) {
        perror("LWhis launcher: realpath");
        return 1;
    }

    char root[PATH_MAX];
    snprintf(root, sizeof(root), "%s", real_executable);
    for (int i = 0; i < 4; i++) {
        if (parent_dir(root) != 0) {
            fprintf(stderr, "LWhis launcher: cannot resolve repo root from %s\n", real_executable);
            return 1;
        }
    }

    char script[PATH_MAX];
    char venv[PATH_MAX];
    char site_packages[PATH_MAX];
    char stdlib_path[PATH_MAX];
    char lib_dynload[PATH_MAX];

    if (
        append_path(script, sizeof(script), root, LWHIS_ENTRYPOINT) != 0 ||
        append_path(venv, sizeof(venv), root, "venv") != 0
    ) {
        fprintf(stderr, "LWhis launcher: path build failed\n");
        return 1;
    }

    int site_written = snprintf(
        site_packages,
        sizeof(site_packages),
        "%s/lib/python%s/site-packages",
        venv,
        LWHIS_PYTHON_VERSION
    );
    int stdlib_written = snprintf(
        stdlib_path,
        sizeof(stdlib_path),
        "%s/lib/python%s",
        LWHIS_PYTHON_HOME,
        LWHIS_PYTHON_VERSION
    );
    int dynload_written = snprintf(
        lib_dynload,
        sizeof(lib_dynload),
        "%s/lib/python%s/lib-dynload",
        LWHIS_PYTHON_HOME,
        LWHIS_PYTHON_VERSION
    );
    if (
        site_written <= 0 || (size_t)site_written >= sizeof(site_packages) ||
        stdlib_written <= 0 || (size_t)stdlib_written >= sizeof(stdlib_path) ||
        dynload_written <= 0 || (size_t)dynload_written >= sizeof(lib_dynload)
    ) {
        fprintf(stderr, "LWhis launcher: Python path build failed\n");
        return 1;
    }

    setenv("VIRTUAL_ENV", venv, 1);
    setenv("PYTHONHOME", LWHIS_PYTHON_HOME, 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("LWHIS_ROOT", root, 1);
    chdir(root);

    int python_invocation = argc > 1;
    if (argc == 2 && is_finder_process_serial_arg(argv[1])) {
        python_invocation = 0;
    }

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    PyStatus status;
    config.module_search_paths_set = 1;
    config.site_import = 1;
    config.use_environment = 1;
    config.install_signal_handlers = 1;
    config.parse_argv = python_invocation ? 1 : 0;

    set_wide_string(&config, &config.program_name, real_executable);
    set_wide_string(&config, &config.executable, real_executable);
    set_wide_string(&config, &config.home, LWHIS_PYTHON_HOME);
    append_wide_path(&config, root);
    append_wide_path(&config, site_packages);
    append_wide_path(&config, stdlib_path);
    append_wide_path(&config, lib_dynload);

    if (python_invocation) {
        status = PyConfig_SetBytesArgv(&config, argc, argv);
        if (PyStatus_Exception(status)) {
            Py_ExitStatusException(status);
        }
    } else {
        wchar_t *script_arg = decode_locale_or_exit(script);
        status = PyWideStringList_Append(&config.argv, script_arg);
        PyMem_RawFree(script_arg);
        if (PyStatus_Exception(status)) {
            Py_ExitStatusException(status);
        }
    }

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }

    if (python_invocation) {
        return Py_RunMain();
    }

    FILE *fp = fopen(script, "r");
    if (fp == NULL) {
        perror("LWhis launcher: fopen entrypoint");
        return 1;
    }

    const char *smoke = getenv("LWHIS_LAUNCHER_SMOKE");
    if (smoke != NULL && strcmp(smoke, "1") == 0) {
        fclose(fp);
        int smoke_result = PyRun_SimpleString(
            "import os, sys\n"
            "import rumps\n"
            "from AppKit import NSBundle\n"
            "print('executable=' + sys.executable)\n"
            "print('prefix=' + sys.prefix)\n"
            "print('rumps=' + str(rumps.__file__))\n"
            "print('bundle_id=' + str(NSBundle.mainBundle().bundleIdentifier()))\n"
            "print('entrypoint=" LWHIS_ENTRYPOINT "')\n"
            "print('lwhis_root=' + os.environ.get('LWHIS_ROOT', ''))\n"
        );
        if (Py_FinalizeEx() < 0) {
            smoke_result = 120;
        }
        return smoke_result == 0 ? 0 : 1;
    }

    int result = PyRun_SimpleFileExFlags(fp, script, 1, NULL);
    if (Py_FinalizeEx() < 0) {
        result = 120;
    }
    return result == 0 ? 0 : 1;
}
