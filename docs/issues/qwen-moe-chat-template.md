# Qwen text chat and standalone templates

Resolved for text-only prompts in Wave 2a · Owner `coder-chat` · Wave 3 static review complete. [GUI runtime verification remains open](qwen-gui-runtime.md).

Previously `blackwell_llm --model F:/AI/models/Qwen3.6-35B-A3B --ctx 128 --serve`
reported `template=none` because the tokenizer factory only consulted
`tokenizer_config.json`. The partial checkpoint still cannot generate text.
A successful tokenizer check does not imply a runnable model.

Wave 2b verified the same command reports `template=qwen_thinking`,
then exits with code 1 and no `READY` because MoE generation is disabled.
Use the [Wave 2 handoff](../handoffs/orchestrator-handoff-wave2.md) for
the separate partial-decoder and full GLM-4 chat checks.

The factory now prefers an embedded template. For Qwen3.5 and Qwen3.6
checkpoints without one, it reads up to 1 MiB from `chat_template.jinja`.
The native renderer recognizes the thinking template's structural markers
and accepts plain system, user and assistant messages. It trims ASCII edge
whitespace and omits prior reasoning before the last user query.
Arbitrary Jinja, structured tool calls and media are outside this scope.

The CLI and COM boundary use the default opening `<think>` cue. The
playground and overlay share the same renderer with the template's
`enable_thinking=false` cue for direct replies. The shared adapter passed
MSVC syntax checking. GUI execution remains untested. Both end-of-turn
and end-of-text stop chat, including on Qwen3.5 where generation metadata
only lists end-of-text.

## Offline verification

Run the following PowerShell commands in the MoE worktree after building
`integration_tests` and `blackwell_core` in Release. The two existing-suite
cases passed against local Transformers 5.8.1 reference IDs for both modes.
The COM probe passed on both checkpoints, including insufficient capacity
and UTF-8 byte length. It only creates tokenizers.

```powershell
$env:BLACKWELL_MODELS_DIR = 'F:/AI/models'
& out/build/x64-Release/tests/Release/integration_tests.exe '--gtest_filter=*QwenHybridChat*'
@'
from ctypes import *
from pathlib import Path
import os
r=Path('out/build/x64-Release').resolve()
search=os.add_dll_directory(str(r/'tests/Release'))
dll=WinDLL(str(r/'src/core/Release/blackwell_core.dll'))
p=c_void_p
U=c_uint32
I=c_int32
C=c_char_p
create=dll.CreateBlackwellTokenizer
create.argtypes=[C,POINTER(p)]
create.restype=I
for model in ['Qwen3.6-35B-A3B','Qwen3.5-9B-AWQ-4bit']:
 tok=p()
 assert create((os.environ['BLACKWELL_MODELS_DIR']+'/'+model).encode(),byref(tok))==0
 v=cast(tok,POINTER(POINTER(p)))[0]
 def fn(i,*A): return WINFUNCTYPE(I,p,*A)(v[i])
 def ids(i,*words):
  method=fn(i,*([C]*len(words)),POINTER(I),U,POINTER(U))
  args=(tok,*[s.encode() for s in words]); cnt=U()
  assert method(*args,None,0,byref(cnt))==0
  b=(I*cnt.value)()
  assert method(*args,b,cnt.value-1,byref(cnt))==-2147024774
  assert method(*args,b,cnt.value,byref(cnt))==0
  return list(b)
 try:
  assert ids(2,' Help. ')==[248045,8678,198,12325,13,248046,198]
  assert ids(3,'user',' 你好? ')==[248045,846,198,109266,30,248046,198]
  assert ids(4)==[248045,74455,198,248068,198]
  length=U(); decode=fn(5,I,I,p,U,POINTER(U))
  assert decode(tok,109266,0,None,0,byref(length))==0 and length.value==6
  b=create_string_buffer(length.value+1)
  assert decode(tok,109266,0,b,5,byref(length))==-2147024774
  assert decode(tok,109266,0,b,7,byref(length))==0 and b.value.decode()=='你好'
  for t in (248046,248044):
   stop=I()
   assert fn(6,I,POINTER(I))(tok,t,byref(stop))==0 and stop.value
  print(model,'COM sizing, UTF-8 round trip, cue, stops OK')
 finally: fn(0)(tok)
'@ | python -X utf8 -
```
