"""Two self-contained checksummed generations, published at accepted MPI barriers."""
from pathlib import Path
import hashlib
import json
import os
import time
import uuid
from .checkpoint_io import read_json_shared


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')


class CheckpointStore:
    def __init__(self,directory,identity):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.identity=identity;self.rejected=[]
    def valid_generations(self):
        valid=[];self.rejected=[]
        for slot in range(2):
            path=self.directory/f'checkpoint_{slot}.json'
            if not path.exists():continue
            try:
                envelope=read_json_shared(path)
                if envelope.get('format')!='CFAS_MPI_CHECKPOINT_V1':raise ValueError('Unknown checkpoint format')
                signed={k:envelope[k] for k in ('sequence','identity','payload')}
                if hashlib.sha256(canonical(signed)).hexdigest()!=envelope['sha256']:raise ValueError('Checksum mismatch')
                if envelope['identity']!=self.identity:raise ValueError('Scientific input/engine identity mismatch')
                if envelope['sequence']<0 or envelope['sequence']%2!=slot:raise ValueError('Invalid generation sequence')
                valid.append(envelope)
            except (OSError,ValueError,KeyError,TypeError) as error:self.rejected.append({'path':str(path),'error':str(error)})
        return sorted(valid,key=lambda x:x['sequence'])
    def load(self):
        valid=self.valid_generations()
        if not valid:raise ValueError(f'No valid checkpoint generation: {self.rejected}')
        return valid[-1]
    def save(self,payload):
        if payload.get('mpi',{}).get('pending_tasks')!=[]:raise ValueError('Checkpoint requires zero pending MPI tasks')
        valid=self.valid_generations()
        if not valid and any((self.directory/f'checkpoint_{i}.json').exists() for i in range(2)):
            raise ValueError('Refuse to overwrite incompatible/corrupt checkpoint evidence')
        sequence=valid[-1]['sequence']+1 if valid else 0
        signed={'sequence':sequence,'identity':self.identity,'payload':payload}
        envelope={'format':'CFAS_MPI_CHECKPOINT_V1',**signed,'sha256':hashlib.sha256(canonical(signed)).hexdigest()}
        data=canonical(envelope);path=self.directory/f'checkpoint_{sequence%2}.json'
        pending=self.directory/f'.checkpoint_{sequence}.{os.getpid()}.{uuid.uuid4().hex}.pending'
        with pending.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
        delays=(.02,.04,.08,.16,.32,.5,.5)
        for attempt in range(len(delays)+1):
            try:os.replace(pending,path);break
            except OSError as error:
                if getattr(error,'winerror',None) not in (5,32,33) or attempt==len(delays):raise
                time.sleep(delays[attempt])
        # Verify actual published bytes before reporting durability.
        published=read_json_shared(path)
        if published!=envelope:raise RuntimeError('Published checkpoint verification failed')
        return {'sequence':sequence,'sha256':envelope['sha256'],'path':str(path),'bytes':len(data)}
