use super::*;

#[test]
fn basic_exec_and_print_capture() {
    let vm = PyVm::new(VmConfig::default()).expect("create vm");
    vm.exec("print('hello', 2 + 3)", "<test>").expect("exec");
    assert_eq!(vm.captured_stdout(), "hello 5\n");
}

#[test]
fn custom_type_matmul_and_dtor() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Dummy {
        val: f64,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for Dummy {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let vm = PyVm::new(VmConfig::default()).expect("create vm");
        let m = vm.new_module("demo").expect("module");
        let ty = vm.new_type(m, "Num").expect("type");
        let drops_c = Arc::clone(&drops);
        vm.bind_func(m, "num(v)", move |args| {
            let v = args[0].as_float()?;
            Ok(PyReturn::userdata(
                ty,
                Dummy {
                    val: v,
                    drops: Arc::clone(&drops_c),
                },
            ))
        })
        .expect("bind num");
        let drops_m = Arc::clone(&drops);
        vm.bind_method(ty, "__matmul__(self, other)", move |args| {
            let a = args[0]
                .downcast_ref::<Dummy>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
            let b = args[1]
                .downcast_ref::<Dummy>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
            Ok(PyReturn::userdata(
                ty,
                Dummy {
                    val: a.val * b.val,
                    drops: Arc::clone(&drops_m),
                },
            ))
        })
        .expect("bind matmul");
        vm.bind_property(ty, "val", move |args| {
            let a = args[0]
                .downcast_ref::<Dummy>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected Num"))?;
            Ok(PyReturn::Float(a.val))
        })
        .expect("bind val");

        vm.exec(
            "import demo\na = demo.num(6.0)\nb = demo.num(7.0)\nc = a @ b\nprint(c.val)\n",
            "<test>",
        )
        .expect("exec");
        assert_eq!(vm.captured_stdout().trim(), "42.0");
    }
    assert_eq!(drops.load(Ordering::SeqCst), 3);
}

#[test]
fn call_global_eval_dict_and_argv() {
    let vm = PyVm::new(VmConfig::default()).expect("create vm");
    vm.set_argv(&["train.py".to_owned(), "--lr".to_owned(), "0.01".to_owned()])
        .expect("set_argv");
    vm.exec(
        "import sys\ndef score(p, c, a):\n    return {'ok': a in c, 'len': len(p), 'argv0': \
         sys.argv[0]}\n",
        "<test>",
    )
    .expect("exec");
    let res = vm
        .call_global(
            "score",
            &[
                PyVal::Str("hello".to_owned()),
                PyVal::Str("answer is 42".to_owned()),
                PyVal::Str("42".to_owned()),
            ],
        )
        .expect("call_global");
    assert_eq!(
        res,
        PyVal::Dict(vec![
            ("ok".to_owned(), PyVal::Bool(true)),
            ("len".to_owned(), PyVal::Int(5)),
            ("argv0".to_owned(), PyVal::Str("train.py".to_owned())),
        ])
    );
    let ev = vm.eval("1 + 2 * 3").expect("eval");
    assert_eq!(ev, PyVal::Int(7));
}

#[test]
fn watchdog_aborts_infinite_loop() {
    let vm = PyVm::new(VmConfig {
        max_heap_bytes: 16 * 1024 * 1024,
        timeout_ms: 50,
    })
    .expect("create vm");
    let err = vm
        .exec("while True:\n    pass\n", "<loop>")
        .expect_err("expected timeout");
    let msg = err.to_string();
    assert!(
        msg.contains("TimeoutError"),
        "expected TimeoutError, got: {msg}"
    );
}

#[test]
fn sandbox_blocks_stdc_pkpy_array2d_sleep_input_and_subclassing() {
    let vm = PyVm::new(VmConfig::default()).expect("create vm");
    let m = vm.new_module("demo2").expect("module");
    let _ty = vm.new_type(m, "Sealed").expect("type");

    assert!(vm.exec("import stdc\nstdc.malloc(16)\n", "<stdc>").is_err());
    assert!(
        vm.exec("import pkpy\npkpy.watchdog_end()\n", "<pkpy>")
            .is_err()
    );
    assert!(
        vm.exec("from array2d import array2d\narray2d(10, 10)\n", "<arr2d>")
            .is_err()
    );
    assert!(
        vm.exec("import time\ntime.sleep(0.01)\n", "<sleep>")
            .is_err()
    );
    assert!(vm.exec("input('x')\n", "<input>").is_err());
    assert!(
        vm.exec(
            "import demo2\nclass Evil(demo2.Sealed):\n    pass\n",
            "<subc>"
        )
        .is_err()
    );
    vm.exec("def f(a):\n    return a\n", "<f>").expect("def f");
    for _ in 0..50 {
        assert!(vm.call_global("f", &[]).is_err());
    }
    assert_eq!(
        vm.call_global("f", &[PyVal::Int(9)]).expect("ok"),
        PyVal::Int(9)
    );
}

#[test]
fn per_vm_heap_limit_cannot_be_bypassed_with_try_except() {
    let vm = PyVm::new(VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        timeout_ms: 5_000,
    })
    .expect("create vm");
    // Even if the script catches the first OOM watchdog exception, subsequent over-budget
    // allocations must keep re-arming the watchdog until the VM aborts.
    let err = vm
        .exec(
            "xs = []\nfor _ in range(10):\n    try:\n        for i in range(100000):\n            \
             xs.append('x' * 128)\n    except Exception:\n        pass\n",
            "<oom>",
        )
        .expect_err("expected MemoryError");
    assert!(
        err.to_string().contains("MemoryError"),
        "expected MemoryError, got: {err}"
    );
}

#[test]
fn single_shot_allocation_bombs_raise_memory_error_without_allocating() {
    let vm = PyVm::new(VmConfig {
        max_heap_bytes: 2 * 1024 * 1024,
        timeout_ms: 5_000,
    })
    .expect("create vm");
    // Empty sequence huge repetition must short-circuit immediately without UB/hang.
    assert_eq!(
        vm.eval("'' * (1 << 32)").expect("empty str mul"),
        PyVal::Str(String::new())
    );
    assert_eq!(
        vm.eval("[] * (1 << 30)").expect("empty list mul"),
        PyVal::List(Vec::new())
    );
    for code in [
        "s = 'x' * 100000000",
        "s = 100000000 * 'x'",
        "xs = [0] * 10000000",
        "xs = 10000000 * [0]",
        "s = '1'.zfill(100000000)",
        "s = '1'.ljust(100000000)",
        "s = '1'.rjust(100000000)",
        "s = ('a' * 1000).replace('a', 'b' * 50000)",
        "s = ('x' * 10000).join([''] * 1000)",
        "s = ''.join(['x' * 100000] * 1000)",
    ] {
        let before = vm.vm_heap_used_bytes();
        let err = vm.exec(code, "<bomb>").expect_err("expected MemoryError");
        assert!(
            err.to_string().contains("MemoryError"),
            "code `{code}` expected MemoryError, got: {err}"
        );
        let after = vm.vm_heap_used_bytes();
        assert!(
            after < before + 256 * 1024,
            "single-shot bomb `{code}` should not allocate huge heap (before={before}, \
             after={after})"
        );
    }
    // Small repetitions still work cleanly.
    assert_eq!(
        vm.eval("'ab' * 3").expect("str mul"),
        PyVal::Str("ababab".to_owned())
    );
    assert_eq!(
        vm.eval("3 * [1, 2]").expect("list rmul"),
        PyVal::List(vec![
            PyVal::Int(1),
            PyVal::Int(2),
            PyVal::Int(1),
            PyVal::Int(2),
            PyVal::Int(1),
            PyVal::Int(2),
        ])
    );
}

#[test]
fn sandboxed_import_callback_dialect_hints_and_exception_preservation() {
    let vm = PyVm::new(VmConfig::default()).expect("create vm");
    assert!(vm.exec("import missing_mod", "<no_imp>").is_err());

    vm.set_import_callback(|rel| {
        if rel == "helper_mod.py" {
            Some("VAL = 41\ndef add1(x): return x + 1\n".to_owned())
        } else {
            None
        }
    });
    vm.exec(
        "import helper_mod\nprint(helper_mod.add1(helper_mod.VAL))",
        "<imp>",
    )
    .expect("sandboxed import");
    assert_eq!(vm.captured_stdout().trim(), "42");

    // Re-entrant callback preserves nested ValueError instead of flattening to RuntimeError.
    let m = vm.new_module("reent").expect("mod");
    vm.bind_func(m, "apply(fn, x)", move |args| {
        let x = args[1].as_int()?;
        let out = args[0].call_with(vec![PyReturn::Int(x * 2)], |r| r.as_int())?;
        Ok(PyReturn::Int(out + 1))
    })
    .expect("bind apply");
    vm.exec_in_module(m, "def _cb(v): return v + 10\n", "<m>")
        .expect("exec_in_module");
    vm.bind_func(m, "via_mod(x)", move |args| {
        let x = args[0].as_int()?;
        let out = call_active_module_fn("reent", "_cb", vec![PyReturn::Int(x)], |r| r.as_int())?;
        Ok(PyReturn::Int(out))
    })
    .expect("bind via_mod");
    assert_eq!(
        vm.eval("__import__('reent').apply(lambda z: z + 3, 5)")
            .expect("apply"),
        PyVal::Int(14)
    );
    assert_eq!(
        vm.eval("__import__('reent').via_mod(7)").expect("via_mod"),
        PyVal::Int(17)
    );
    vm.exec(
        "import reent\ndef bad(z):\n    raise ValueError('boom')\ncaught = False\ntry:\n    \
         reent.apply(bad, 1)\nexcept ValueError:\n    caught = True\nassert caught\n",
        "<preserve>",
    )
    .expect("preserve ValueError");

    // Dialect hints on unsupported `finally:` and adjacent f-strings.
    let err = vm
        .exec("try:\n    x = 1\nfinally:\n    x = 2\n", "<finally>")
        .expect_err("finally syntax error");
    assert!(
        err.to_string()
            .contains("Hint: PocketPy v2 does not support `finally:`"),
        "expected dialect hint, got: {err}"
    );
    let err2 = vm
        .exec("x = (f'a' f'b')\n", "<fstr>")
        .expect_err("adjacent fstr syntax error");
    assert!(
        err2.to_string()
            .contains("Hint: PocketPy v2 does not concatenate adjacent f-strings"),
        "expected fstr hint, got: {err2}"
    );
}

#[test]
fn per_vm_interrupt_handle_cancels_only_target_slot() {
    let vm1 = PyVm::new(VmConfig::default()).expect("vm1");
    let vm2 = PyVm::new(VmConfig::default()).expect("vm2");
    let m1 = vm1.new_module("m1").expect("m1");
    let m2 = vm2.new_module("m2").expect("m2");
    vm1.bind_func(m1, "ping()", |_| Ok(PyReturn::Int(1)))
        .expect("bind m1");
    vm2.bind_func(m2, "ping()", |_| Ok(PyReturn::Int(2)))
        .expect("bind m2");

    let h1 = vm1.interrupt_handle();
    h1.interrupt();

    // Only vm1 is interrupted; vm2 continues unaffected.
    let err1 = vm1
        .exec("import m1\nm1.ping()", "<vm1>")
        .expect_err("vm1 must be interrupted");
    assert!(
        err1.to_string().contains("KeyboardInterrupt"),
        "expected KeyboardInterrupt on vm1, got: {err1}"
    );
    assert_eq!(
        vm2.eval("__import__('m2').ping()").expect("vm2 ok"),
        PyVal::Int(2)
    );
    h1.clear();
    assert_eq!(
        vm1.eval("__import__('m1').ping()").expect("vm1 resumed"),
        PyVal::Int(1)
    );
}
