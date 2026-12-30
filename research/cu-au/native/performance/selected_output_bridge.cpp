// Read-only bridge into the unchanged official IPhreeqc DLL. Each context
// references one persistent engine id owned by its Python adapter. No solver
// sources, equations, tolerances or database objects are changed.
#include <windows.h>
#include <cstring>
#include <new>
struct Value { int type; union { long integer; double real; char* text; int error; } data; };
static_assert(sizeof(Value)==16,"IPhreeqc VAR ABI mismatch");
struct Context {
 HMODULE module=nullptr; int id=-1;
 int (__cdecl *rows)(int)=nullptr; int (__cdecl *columns)(int)=nullptr;
 int (__cdecl *get)(int,int,int,Value*)=nullptr;
 int (__cdecl *clear)(Value*)=nullptr;
 ~Context(){if(module)FreeLibrary(module);}
};
extern "C" __declspec(dllexport) void* pp_attach(const wchar_t* path,int id){
 Context* c=new(std::nothrow) Context; if(!c)return nullptr;
 c->module=LoadLibraryW(path);c->id=id;
 if(c->module){
  c->rows=reinterpret_cast<decltype(c->rows)>(GetProcAddress(c->module,"GetSelectedOutputRowCount"));
  c->columns=reinterpret_cast<decltype(c->columns)>(GetProcAddress(c->module,"GetSelectedOutputColumnCount"));
  c->get=reinterpret_cast<decltype(c->get)>(GetProcAddress(c->module,"GetSelectedOutputValue"));
  c->clear=reinterpret_cast<decltype(c->clear)>(GetProcAddress(c->module,"VarClear"));
 }
 if(!c->module||!c->rows||!c->columns||!c->get||!c->clear){delete c;return nullptr;}
 return c;
}
extern "C" __declspec(dllexport) void pp_detach(void* ptr){delete static_cast<Context*>(ptr);}
extern "C" __declspec(dllexport) int pp_table(void* ptr,char* headers,int header_bytes,double* values,int count){
 Context* c=static_cast<Context*>(ptr);
 if(!c||!headers||!values||header_bytes<1)return -1;
 const int rows=c->rows(c->id),cols=c->columns(c->id);
 if(rows!=2||cols!=count)return -2;
 int offset=0;
 for(int column=0;column<cols;++column){
  Value head{};int rc=c->get(c->id,0,column,&head);
  if(rc||head.type!=4){c->clear(&head);return -3;}
  size_t length=std::strlen(head.data.text)+1;
  if(length>static_cast<size_t>(header_bytes-offset)){c->clear(&head);return -4;}
  std::memcpy(headers+offset,head.data.text,length);offset+=static_cast<int>(length);c->clear(&head);
  Value v{};rc=c->get(c->id,rows-1,column,&v);
  if(rc||(v.type!=2&&v.type!=3)){c->clear(&v);return -5;}
  values[column]=(v.type==3)?v.data.real:static_cast<double>(v.data.integer);c->clear(&v);
 }
 return offset;
}
