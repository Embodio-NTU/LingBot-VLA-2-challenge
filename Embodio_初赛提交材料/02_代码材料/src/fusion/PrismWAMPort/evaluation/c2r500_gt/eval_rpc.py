"""Loopback-only tensor RPC between isolated policy and simulator environments."""
import io
import socket
import struct
import numpy as np
MAX_MESSAGE=8*1024**2

def read_exact(sock,n):
    chunks=[]
    while n:
        b=sock.recv(n)
        if not b: raise EOFError('RPC connection closed')
        chunks.append(b);n-=len(b)
    return b''.join(chunks)

def receive(sock):
    n=struct.unpack('!I',read_exact(sock,4))[0]
    if n>MAX_MESSAGE:raise ValueError('Oversized RPC message')
    with np.load(io.BytesIO(read_exact(sock,n)),allow_pickle=False) as payload:
        return {k:payload[k] for k in payload.files}

def send(sock,**payload):
    f=io.BytesIO();np.savez(f,**payload);b=f.getvalue()
    if len(b)>MAX_MESSAGE:raise ValueError('Oversized RPC message')
    sock.sendall(struct.pack('!I',len(b))+b)

class Client:
    def __init__(self,port):
        self.sock=socket.create_connection(('127.0.0.1',port),timeout=1200)
    def call(self,op,**payload):
        send(self.sock,op=np.array(op),**payload);out=receive(self.sock)
        if str(out.get('status'))!='ok':raise RuntimeError(str(out.get('error')))
        return out
    def close(self):self.sock.close()
