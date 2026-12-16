file(REMOVE_RECURSE
  "libsundials_sunnonlinsolauto.a"
  "libsundials_sunnonlinsolauto.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang C)
  include(CMakeFiles/sundials_sunnonlinsolauto_static.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
