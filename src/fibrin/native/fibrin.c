/* One translation unit keeps development builds quick. Parse the selected
 * interpreter's headers once and let release builds inline bridge calls. */
#include "frame.c"
#include "objects.c"
#include "numbers.c"
#include "buffer.c"
#include "array.c"
#include "classes.c"

#ifdef FIBRIN_EMBED
#include "embed.c"
#else
#include "module.c"
#include "call.c"
#include "fibrin_extension.c"
#endif
