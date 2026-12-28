"""Enumerate the local RealSense devices on explicit request. No stream is opened."""
import ctypes as ct
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/'robot/libs/librealsense2.so.2.54'))
ptr=ct.c_void_p
integer=ct.c_int
text=ct.c_char_p

def bind(name,ret,*args):
    f=getattr(lib,'rs2_'+name)
    f.argtypes=list(args)
    f.restype=ret
    return f

def invoke(name,ret,*args):
    e=ptr()
    f=bind(name,ret,*[t for t,v in args],ct.POINTER(ptr))
    value=f(*[v for t,v in args],ct.byref(e))
    if e.value:
        msg=bind('get_error_message',text,ptr)(e)
        bind('free_error',None,ptr)(e)
        raise RuntimeError(msg.decode('utf-8','replace'))
    return value

def main():
    version=invoke('get_api_version',integer)
    context=invoke('create_context',ptr,(integer,version))
    try:
        devices=invoke('query_devices',ptr,(ptr,context))
        try:
            count=invoke('get_device_count',integer,(ptr,devices))
            if count==0:print('未检测到 RealSense，请检查 USB 连接和设备权限。')
            for i in range(count):
                d=invoke('create_device',ptr,(ptr,devices),(integer,i))
                try:
                    fields=[invoke('get_device_info',text,(ptr,d),(integer,k)).decode('utf-8','replace') for k in (0,1)]
                    print(*fields,sep='    ')
                finally:
                    bind('delete_device',None,ptr)(d)
        finally:
            bind('delete_device_list',None,ptr)(devices)
    finally:
        bind('delete_context',None,ptr)(context)

if __name__=='__main__':main()

