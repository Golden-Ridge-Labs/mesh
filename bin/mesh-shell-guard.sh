MESH_GUARD_ROOT="${${(%):-%x}:A:h:h}"
MESH_GUARD="$MESH_GUARD_ROOT/bin/mesh-kill-guard.sh"

mesh_guard_scope() { [[ "${PWD:A}" == "$MESH_GUARD_ROOT" || "${PWD:A}" == "$MESH_GUARD_ROOT"/* ]] }

mesh_guard_path() {
  local d="$MESH_GUARD_ROOT/bin/guard"
  local -a pp
  pp=( "${(@s.:.)PYTHONPATH}" )
  path=( "${(@)path:#$d}" )
  pp=( "${(@)pp:#$d}" )
  if mesh_guard_scope; then
    path=( "$d" "$path[@]" )
    export PYTHONPATH="$d${pp:+:${(j.:.)pp}}" MESH_NO_NUMPY_ENFORCE=1
  else
    if (( ${#pp} )); then export PYTHONPATH="${(j.:.)pp}"; else unset PYTHONPATH; fi
    unset MESH_NO_NUMPY_ENFORCE
  fi
  return 0
}

mesh-guard-accept-line() {
  if mesh_guard_scope && "$MESH_GUARD" --match "$BUFFER"; then
    zle -I
    "$MESH_GUARD"
  elif mesh_guard_scope && "$MESH_GUARD_ROOT/bin/mesh-no-numpy-guard.py" --match "$BUFFER"; then
    zle -I
  else
    zle .accept-line
    return
  fi
  BUFFER=""
  zle reset-prompt
}

kill() {
  mesh_guard_scope && "$MESH_GUARD" --match "kill $*" && { "$MESH_GUARD"; return 2; }
  builtin kill "$@"
}

autoload -Uz add-zsh-hook
add-zsh-hook chpwd mesh_guard_path
mesh_guard_path
zle -N accept-line mesh-guard-accept-line
