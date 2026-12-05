# missile-kernels

Kernels HIP gfx906 (`/kernels/*.hip`) compilés par `build.rs` en **un** code object ELF
embarqué : `missile_kernels::CODE_OBJECT` (chargé avec `missile_hip::Module::load`) et
`missile_kernels::kernel_names()`.

## Ajouter un kernel

1. Créer `/kernels/<nom>.hip` avec `#include "include/vm.h"` (en-tête gfx906 ou son
   émulation CPU, structures d'arguments, helpers partagés `block.h`, `a8.h`, `qdot.h`).
2. Point d'entrée : `VM_KERNEL __launch_bounds__(BLOCK) void vm_<nom>(const <Nom>Args a)` —
   un seul argument, une struct passée par valeur, déclarée dans `kernels/include/args/*.h`
   avec un `static_assert(sizeof(...))`.
3. Ajouter dans `src/args/<famille>.rs` la struct `#[repr(C)]` identique (tests de taille et
   d'offsets avec `offset_of!`) et son `impl Kernel` (nom + géométrie de lancement).
4. Tester en émulation contre la référence CPU : `missile_kernels::emu::run(&args)` (feature
   `emu`, activée pour les tests de la crate), puis `cargo test -p missile-kernels --release`
   et `scripts/kernel_report.sh --release` (VGPR/SGPR, spills, scratch, LDS, occupation).

Tous les `.hip` sont inclus dans une unité unique générée : les noms de symboles et de
macros doivent être uniques entre fichiers.

## Émulation CPU (feature `emu`)

`build.rs` recompile les mêmes sources pour l'hôte (`clang++` ou `$CXX`, C++20,
`-DOPTI_EMULATE`, `kernels/include/emu.h`), une copie par appareil émulé (0 et 1).
Un lancement s'exécute sur le thread appelant : blocs l'un après l'autre, threads du bloc
en fibres (ucontext) commutées aux barrières, opérations de wave et attentes de drapeau.
Deux lancements sur des appareils différents peuvent tourner en parallèle (2 GPU qui
s'attendent par drapeaux). Contraintes : opérations de wave et `__syncthreads` atteintes
par toutes les lanes vivantes, pas de builtin `__builtin_amdgcn_*` hors `gfx906.h`, maths
via `__builtin_*` (pas d'en-tête libm), pas d'attente entre blocs d'un même lancement.

## Compilateur

`build.rs` cherche, dans l'ordre : `MISSILE_HIP_CLANG`, `/opt/rocm/llvm/bin/clang`,
`/opt/homebrew/opt/llvm/bin/clang` (clang ≥ 17 avec la cible AMDGPU et `ld.lld`).
Sans compilateur : avertissement cargo et `CODE_OBJECT = None`.

- macOS : `brew install llvm lld`.
- Machine MI50 (Linux, ROCm installé) : rien à faire, `/opt/rocm/llvm/bin/clang` est pris ;
  sinon `MISSILE_HIP_CLANG=/chemin/vers/clang cargo build --release`.

Le code object produit sur macOS est identique en nature (ELF gfx906) à celui produit
sur la machine cible ; seul `libamdhip64` est requis à l'exécution (`missile-hip`).
