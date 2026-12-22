"""Stage the pinned Particle Sliders host for the official ParticleGAN 0.16 wheel."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZipFile

PG_VERSION = "0.16.0"
PG_COMMIT = "0ee34a042146c8cfda9e0200783870b6b33eee83"
PG_WHEEL_SHA = "cd67048585fe310838982784bf3ef78a486d83038373927a01d37e2eeb3814e6"
CORE_COMMIT = "f9418834c71c65f85ccddfd9ba501d3741882cbb"
CORE_ENGINE_SHA = "3b47fc4d08cadf7192c16d4ce173800fa6bbd37c3dd1ede479f31182f3114908"
CORE_INIT_SHA = "51899ddd21722fb62535b730c7bd31e7f178b5b000f3fcc564fa87e2100c6d6a"
PG_INIT_SHA = "251dd041951c579a82bcaa5f8c83ba1e465e89abb99a939a153f753c314dddfc"
CORE_VERSION = "0.15.3+inkling.pg016.2"
PACKAGE = "packages/particle-sliders-core"
RELEASES = {
    PG_VERSION: (PG_COMMIT, PG_WHEEL_SHA, CORE_VERSION),
    "0.16.2": (
        "c2f5e76396d0922876b60303d7551302af892bc9",
        "5d5fe74b8c7f3c01897544f8018885e0a91a8e243bfc1c5ea2a017c58cef20a2",
        "0.15.3+inkling.pg0162.1",
    ),
}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def stage(core, wheel, out, *, pg_version=PG_VERSION):
    pg_commit, pg_wheel_sha, core_version = RELEASES[pg_version]
    if sha(wheel.read_bytes()) != pg_wheel_sha:
        raise ValueError("ParticleGAN wheel does not match the published SHA-256")
    archive = subprocess.check_output(
        ["git", "-C", str(core), "archive", CORE_COMMIT, PACKAGE]
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    package = out / PACKAGE
    source = package / "src/particle_sliders"
    engine = source / "engine.py"
    original = engine.read_bytes()
    if sha(original) != CORE_ENGINE_SHA:
        raise ValueError("unexpected Particle Sliders source")
    updated = original.decode()
    updates = {
        "Conditional native-response GAN using released ParticleGAN 0.12.0": f"Conditional native-response GAN using released ParticleGAN {pg_version}",
        "PG_VERSION = '0.12.0'": f"PG_VERSION = '{pg_version}'",
        "PG_SOURCE_PROFILE = 'release-0.12.0'": f"PG_SOURCE_PROFILE = 'release-{pg_version}'",
        "8ae6ea792d61f7d3e0a6d19b90cd403b50b7eba54d6c5bac48e09324eeac418d": pg_wheel_sha,
        "3256a05867688ab7ec0e5b4f50354c14d6972e6f": pg_commit,
        "from particlegan.optim.constraint_geometry import constraint_geometry_backward": (
            "from particlegan.optim.constraint_geometry import constraint_geometry_backward\n"
            "from particlegan.training import bind_formulation_records"
        ),
        "if preset not in ('bispf_optimized', 'bispf', 'empf'):": (
            "if preset not in ('bispf_optimized', 'bispf', 'empf', 'unified_v17'):"
        ),
        "only explicitly selected public BISPF and EMPF presets are admitted": "only explicitly selected released presets are admitted",
        "if preset == 'empf' and optimizer_dense_profile != 'recipe':": (
            "if preset in ('empf', 'unified_v17') and optimizer_dense_profile != 'recipe':"
        ),
        "EMPF requires the stock recipe optimizer profile": "the selected recipe requires its stock optimizer profile",
        "if preset == 'empf':\n            self.optimizer_policy": (
            "if preset in ('empf', 'unified_v17'):\n            self.optimizer_policy"
        ),
        "        if set(overrides) - allowed:\n": (
            "        if preset == 'unified_v17':\n"
            "            allowed.add('rhbi_cond_ot_weight')\n"
            "        if set(overrides) - allowed:\n"
        ),
        "        if preset == 'empf':\n            from particlegan.empf import bind_empf_record\n\n            bind_empf_record(self.opt_d.record, self.loss, self.spread)": (
            "        bind_formulation_records(self.recipe, self.opt_d, self.loss, self.spread, generator=self.network)"
        ),
        "        connected = torch.autograd.grad(generated.sum(), parameters, retain_graph=True, allow_unused=True)\n        if any(gradient is None for gradient in connected):": (
            "        if self.recipe.effective_critic_formulation == 'unified_v17':\n"
            "            self.opt_g.zero_grad(set_to_none=True)\n"
            "            generated.sum().backward(retain_graph=True, inputs=parameters)\n"
            "            disconnected = any(p.grad is None for p in parameters)\n"
            "        else:\n"
            "            connected = torch.autograd.grad(generated.sum(), parameters, retain_graph=True, allow_unused=True)\n"
            "            disconnected = any(gradient is None for gradient in connected)\n"
            "        if disconnected:"
        ),
    }
    if pg_version == "0.16.2":
        updates.pop("        if set(overrides) - allowed:\n")
        updates["    def _step(self):\n"] = (
            "    def _generator_loss(self, fake, real, condition, row_ids, examples):\n"
            "        return self.loss.g_loss(self.critic(fake, condition), self.critic(real, condition))\n\n"
            "    def _step(self):\n"
        )
        updates[
            "            g_adv = self.loss.g_loss(self.critic(g_fake, g_condition), self.critic(g_real, g_condition))"
        ] = "            g_adv = self._generator_loss(g_fake, g_real, g_condition, g_ids, g_selected)"
    for old, replacement in updates.items():
        if updated.count(old) != 1:
            raise ValueError(f"the expected Core change is not unique: {old}")
        updated = updated.replace(old, replacement, 1)
    engine.write_text(updated)
    pyproject = package / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text()
        .replace('version = "0.15.3"', f'version = "{core_version}"', 1)
        .replace("particlegan==0.12.0", f"particlegan=={pg_version}", 1)
    )
    with ZipFile(wheel) as zip_file:
        sources = {
            name.removeprefix("particlegan/"): sha(zip_file.read(name))
            for name in sorted(zip_file.namelist())
            if name.startswith("particlegan/") and name.endswith(".py")
        }
    init_path = source / "initialization.py"
    init_source = init_path.read_bytes()
    if sha(init_source) != CORE_INIT_SHA or sources["init.py"] != PG_INIT_SHA:
        raise ValueError("unexpected Core or ParticleGAN initializer source")
    init_path.write_text(
        init_source.decode()
        .replace(
            "3534ff23efa413cdf8b4125b91e0d30671d873b3e2958547d4e744b750454b9b",
            PG_INIT_SHA,
            1,
        )
        .replace('if version != "0.12.0"', f'if version != "{pg_version}"', 1)
        .replace(
            "recorded ParticleGAN 0.12.0 initializer",
            f"recorded ParticleGAN {pg_version} initializer",
            1,
        )
    )
    manifest = {
        "version": pg_version,
        "source_profile": f"release-{pg_version}",
        "source_commit": pg_commit,
        "wheel_sha256": pg_wheel_sha,
        "python_sources": sources,
    }
    (source / "engine_release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "core-port.json").write_text(
        json.dumps(
            {
                "core_parent": CORE_COMMIT,
                "parent_engine_sha256": CORE_ENGINE_SHA,
                "host_engine_sha256": sha(engine.read_bytes()),
                "host_initializer_sha256": sha(init_path.read_bytes()),
                "particlegan_initializer_sha256": PG_INIT_SHA,
                "core_version": core_version,
                "particlegan_wheel_sha256": pg_wheel_sha,
            },
            indent=2,
        )
        + "\n"
    )
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("core", "wheel", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--pg-version", choices=RELEASES, default=PG_VERSION)
    args = parser.parse_args()
    print(stage(args.core, args.wheel, args.out, pg_version=args.pg_version))
