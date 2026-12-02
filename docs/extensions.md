# Extensions

Code, configs and techniques that do not ship here live in a separate package, registered through entry points:

```toml
[project.entry-points."nablapo.extensions"]
myext = "myext_pkg"             # importable as nablapo.ext.myext; its technique blocks are myext.<block>
[project.entry-points."nablapo.tasks"]
mytask = "myext_pkg.tasks:MyTask"
```

`nablapo.ext.<name>` is the registered module itself. Nothing is imported until a name under `nablapo.ext` is used,
the task registry is listed, or a config names an extension block. Extension technique blocks come from the
package's `technique_blocks()` mapping (name -> TOML text) or its `configs/tech/<block>.toml`. Public configs never
reference extension blocks (`tools/check_configs.py`).
