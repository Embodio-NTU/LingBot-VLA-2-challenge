"""CPU augmentation contracts. Run against an applied patch, not pristine vendor."""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

SOURCE=Path(os.environ['AUG_SOURCE'])
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
aug=module('aug_under_test',SOURCE/'lingbotvla/data/vla_data/augment.py')


def config(profile='v1'):
    return {'profile':profile,'teacher_uses_clean':True,'color':{'p':1},'geometric':{'p':1},'texture':{'p':0},'distractor':{'p':0}}


def fixture():
    return torch.arange(3*32*40).reshape(3,32,40).remainder(256).to(torch.uint8)


class Samples(Dataset):
    def __len__(self):return 12
    def __getitem__(self,index):
        obj=aug.SampleAugment(config(),42,3,index,'unused','task')
        return obj.apply_pair({'camera_top':fixture()})[0]['camera_top']


class Contracts(unittest.TestCase):
    def test_workers(self):
        reference=None
        for workers in (0,2,4):
            value=torch.cat(list(DataLoader(Samples(),batch_size=2,num_workers=workers)),0)
            if reference is None:reference=value
            else:self.assertTrue(torch.equal(reference,value))

    def test_teacher_temporal(self):
        obj=aug.SampleAugment(config(),42,3,1,'unused','task');im=fixture()
        s,t,fs,ft=obj.apply_pair({'camera_top':im},{'camera_top':im})
        self.assertTrue(torch.equal(s['camera_top'],fs['camera_top']))
        self.assertTrue(torch.equal(t['camera_top'],ft['camera_top']))
        expected=aug.tensor_image(aug.geometry(aug.uint8_hwc(im),obj.geom),im)
        self.assertTrue(torch.equal(t['camera_top'],expected))
        self.assertFalse(torch.equal(s['camera_top'],t['camera_top']))

    def test_v2_temporal_and_distractors(self):
        import hashlib,json
        from PIL import Image
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cut=np.zeros((8,8,4),np.uint8);cut[:,:,:3]=[150,30,20];cut[:,:,3]=255
            Image.fromarray(cut).save(root/'cut.png')
            (root/'manifest.json').write_text(json.dumps({'source':'release_clean_first_head_frames','items':[{'file':'cut.png','task':'other','sha256':hashlib.sha256((root/'cut.png').read_bytes()).hexdigest()}]}))
            c=config('v2');c['texture']={'p':1,'source':'procedural'};c['distractor']={'p':1,'library_dir':str(root),'max_count':1}
            im=torch.full((3,64,64),200,dtype=torch.uint8)
            colors={'camera_top':{'table':np.array([200,200,200]),'wall':np.array([80,80,80])}}
            with patch.object(aug,'episode_colors',return_value=colors):
                obj=aug.SampleAugment(c,42,3,1,'unused','task')
                student,teacher,fs,ft=obj.apply_pair({'camera_top':im},{'camera_top':im})
            self.assertTrue(torch.equal(student['camera_top'],fs['camera_top']))
            self.assertTrue(torch.equal(teacher['camera_top'],ft['camera_top']))

    def test_global_rng_independent(self):
        a=Samples()[5];torch.manual_seed(999);np.random.seed(999)
        self.assertTrue(torch.equal(a,Samples()[5]))

    def test_profile_gate(self):
        for profile in ('none','v1','v2'):
            self.assertFalse(aug.enabled(config(profile),policy_eval=True))
        self.assertFalse(aug.enabled({}))

    def test_unseen(self):
        with self.assertRaises(ValueError):aug.safe_path('/tmp/assets/unseen/image.png')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'unseen').mkdir();(root/'seen').symlink_to(root/'unseen')
            with self.assertRaises(ValueError):aug.safe_path(root/'seen')

    def test_procedural_does_not_open_seen(self):
        from unittest.mock import patch
        with patch.object(aug,'texture_files',side_effect=AssertionError('read seen')):
            value=aug.make_texture({'source':'procedural','seen_dir':'/unseen'},aug.sample_rng(1,2,3))
            self.assertEqual(value.shape,(256,256,3))

    def test_state_labels_unchanged(self):
        c=config();c['state_noise']={'enabled':True,'std':.1}
        obj=aug.SampleAugment(c,1,1,1,'unused','task')
        state=torch.ones(14);absolute=torch.ones(50,14)*2
        labels=absolute-state;before=labels.clone()
        noisy=obj.perturb_state(state)
        self.assertTrue(torch.equal(labels,before));self.assertFalse(torch.equal(noisy,state))

    def test_none_original_prepare_images(self):
        original=os.environ.get('AUG_ORIGINAL_SOURCE')
        if not original:self.fail('AUG_ORIGINAL_SOURCE required for bitwise regression')
        old=module('old_transform',Path(original)/'lingbotvla/data/vla_data/transform.py')
        new=module('new_transform',SOURCE/'lingbotvla/data/vla_data/transform.py')
        observation={'state':torch.ones(14),'image':{k:fixture() for k in ['camera_top','camera_wrist_left','camera_wrist_right']}}
        before=old.prepare_images(None,copy.deepcopy(observation),train=False,use_depth_align=True,return_augment_params=True)
        after=new.prepare_images(None,copy.deepcopy(observation),train=False,use_depth_align=True,return_augment_params=True)
        def check(a,b):
            if isinstance(a,torch.Tensor):self.assertTrue(torch.equal(a,b))
            elif isinstance(a,np.ndarray):self.assertTrue(np.array_equal(a,b))
            elif isinstance(a,(tuple,list)):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):check(x,y)
            else:self.assertEqual(a,b)
        check(before,after)

    def test_feature_transform_inference_and_labels(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from lingbotvla.data.vla_data import utils
        def feature():
            f=utils.FeatureTransform.__new__(utils.FeatureTransform)
            f.org_features={'actions':['action.arm']};f.actions_convert_from_state={}
            f.actions=['action.arm'];f.action_subtract_state={'action.arm':True};f.action_relative_type={}
            f.chunk_size=2;f.normalizer=None;f.return_item_befor_padding=False
            f.model_config=SimpleNamespace(max_state_dim=2,max_action_dim=2)
            f.disabled_image_features=False;f.image_augment=False;f.use_depth_align=True;f.use_future_image=False
            f.feature_config=SimpleNamespace(images=['camera_top']);f.tokenizer=None
            f.processor=SimpleNamespace(image_processor=lambda x:{'pixel_values':x.float()/127.5-1})
            f.convert_features=lambda item,w_action:copy.deepcopy(item)
            f.pad_and_concat=lambda item,w_action:{'state':item['observation.state.arm'],'action':item['action.arm'],'image':{'camera_top':fixture()},'prompt':item['task'],'action_is_pad':torch.zeros(2),'state_joint_mask':torch.ones(2),'action_joint_mask':torch.ones(2),'chunk_joint_mask':torch.ones(2,2)}
            return f
        item={'action.arm':torch.full((2,2),2.),'observation.state.arm':torch.ones(2),'action.arm_is_pad':torch.zeros(2),'task':'original'}
        with patch.object(utils,'compute_image_token_count',return_value=10), patch.object(utils,'prepare_language',side_effect=lambda model,tokenizer,b:(b['prompt'],None)):
            baseline=feature().apply(copy.deepcopy(item),policy_eval=True)
            for profile in ('none','v1','v2'):
                class Bomb:
                    @property
                    def config(self):raise AssertionError('Inference touched augmentation')
                actual=feature().apply(copy.deepcopy(item),policy_eval=True,aug_context=Bomb())
                for key in ('images','pil_images','state'):
                    self.assertTrue(torch.equal(baseline[key],actual[key]))
                self.assertEqual(actual['lang_tokens'],'original')
            clean=feature().apply(copy.deepcopy(item))
            old_utils=module('lingbotvla.data.vla_data._original_utils',Path(os.environ['AUG_ORIGINAL_SOURCE'])/'lingbotvla/data/vla_data/utils.py')
            with patch.object(old_utils,'compute_image_token_count',return_value=10), patch.object(old_utils,'prepare_language',side_effect=lambda model,tokenizer,b:(b['prompt'],None)):
                original=old_utils.FeatureTransform.apply(feature(),copy.deepcopy(item))
            self.assertEqual(set(clean),set(original))
            for key in clean:
                if isinstance(clean[key],torch.Tensor):self.assertTrue(torch.equal(clean[key],original[key]),key)
                else:self.assertEqual(clean[key],original[key])
            c=config();c['state_noise']={'enabled':True,'std':.2}
            context=aug.SampleAugment(c,42,1,2,'unused','task');context.seen=['swapped']
            perturbed=feature().apply(copy.deepcopy(item),aug_context=context)
            self.assertTrue(torch.equal(clean['actions'],perturbed['actions']))
            self.assertFalse(torch.equal(clean['state'],perturbed['state']))
            self.assertEqual(perturbed['lang_tokens'],'swapped')

    def test_enclosed_reflection_is_not_background(self):
        import cv2
        image=np.full((128,128,3),220,np.uint8)
        cv2.circle(image,(64,64),32,(30,30,30),-1)
        cv2.circle(image,(64,64),26,(220,220,220),-1)
        mask=aug.region_mask(image,np.array([220,220,220]))
        self.assertFalse(bool(mask[64,64]));self.assertTrue(bool(mask[5,5]))

    def test_brightness_range(self):
        values=[]
        for i in range(400):
            a=aug.SampleAugment({'profile':'v1','color':{'p':1}},42,0,i,'unused','task')
            values.append(a.color[0])
        self.assertGreaterEqual(min(values),.75);self.assertLessEqual(max(values),1.1)
        self.assertGreater(max(values),1.05);self.assertLess(min(values),.8)
        a=aug.SampleAugment({'profile':'v1','color':{'p':1,'brightness':[.9,.9]}},42,0,0,'unused','task')
        self.assertAlmostEqual(a.color[0],.9)

    @staticmethod
    def shadow_scene():
        """White-ish table, a soft shadow touching lit table, and a grey disk with a hard dark rim."""
        import cv2
        table=np.array([240,238,236],np.float32)
        image=np.tile(table,(160,200,1))
        shade=np.zeros((160,200),np.float32);cv2.rectangle(shade,(10,90),(90,150),1,-1)
        shade=cv2.GaussianBlur(shade,(0,0),4)                       # soft shadow edge
        image*=(1-.25*shade)[...,None]                              # 25% darker, same chroma
        cv2.circle(image,(150,60),26,(25,25,25),-1)                  # hard dark rim
        cv2.circle(image,(150,60),20,tuple(float(x) for x in table*.7),-1)  # grey object, shadow-like colour
        return np.clip(image,0,255).astype(np.uint8),table

    def test_shadow_aware_grows_into_shadow_not_objects(self):
        image,table=self.shadow_scene()
        strict=aug.region_mask(image,table);shadow=aug.shadow_region_mask(image,table)
        core=(slice(105,140),slice(20,80))
        self.assertLess(strict[core].mean(),.1)                     # conservative mask skips shadow
        self.assertGreater(shadow[core].mean(),.9)                  # shadow-aware mask covers it
        self.assertFalse(shadow[50:70,140:160].any())               # grey object enclosed by hard edge is protected
        self.assertTrue(np.all(shadow[strict]))                     # never removes conservative pixels

    def test_shadow_aware_only_on_configured_cameras(self):
        image,table=self.shadow_scene()
        colors={'table':table}
        a=aug.SampleAugment({'profile':'v2','texture':{'p':0}},42,0,0,'unused','task')
        head=a.surface_masks('camera_top',image,colors)['table']
        wrist=a.surface_masks('camera_wrist_left',image,colors)['table']
        self.assertTrue(np.array_equal(wrist,aug.region_mask(image,table)))
        self.assertTrue(np.array_equal(head,aug.shadow_region_mask(image,table)))
        b=aug.SampleAugment({'profile':'v2','texture':{'p':0,'shadow_aware_cameras':[]}},42,0,0,'unused','task')
        self.assertTrue(np.array_equal(b.surface_masks('camera_top',image,colors)['table'],aug.region_mask(image,table)))

    def test_seam_filled_but_arm_kept(self):
        wall_c,table_c=np.array([200,200,225.]),np.array([245,245,245.])
        image=np.zeros((120,160,3),np.uint8);image[:50]=wall_c;image[50:]=table_c
        image[46:62]=255                                            # bright edge band left unmasked
        image[40:70,70:90]=20                                       # dark arm crossing the boundary
        wall=np.zeros((120,160),bool);wall[:44]=True
        table=np.zeros((120,160),bool);table[64:]=True
        t,w=aug.fill_seam(table,wall,image,{'table':table_c,'wall':wall_c})
        band=np.zeros((120,160),bool);band[46:62]=True;band[:,68:92]=False
        self.assertTrue(np.all((t|w)[band]))                        # seam closed
        self.assertFalse(np.any((t|w)[44:64,72:88]))                # arm untouched
        self.assertFalse(np.any(t&w))

    @staticmethod
    def texture_dirs(root):
        from PIL import Image
        dirs={}
        for name,colour in (('seen',(200,30,30)),('unseen',(30,30,200))):
            d=root/'background_texture'/name;d.mkdir(parents=True)
            for i in range(2):Image.fromarray(np.full((16,16,3),colour,np.uint8)).save(d/f'{i}.png')
            dirs[name]=str(d)
        return dirs

    def test_oracle_requires_opt_in_and_keeps_other_guards(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            d=self.texture_dirs(Path(tmp))
            c=config('v2');c['texture']={'p':1,'source':aug.ORACLE_SOURCE,'seen_dir':d['seen'],'unseen_dir':d['unseen']}
            aug.oracle_unseen_files.cache_clear();aug.read_oracle_texture.cache_clear()
            with patch.dict(os.environ,{},clear=False):
                os.environ.pop(aug.ORACLE_ENV,None)
                with self.assertRaises(PermissionError):aug.SampleAugment(c,42,0,0,'unused','task')
                with self.assertRaises(PermissionError):aug.read_oracle_texture(d['unseen']+'/0.png')
            with patch.dict(os.environ,{aug.ORACLE_ENV:'yes'}):
                aug.oracle_unseen_files.cache_clear()
                with self.assertRaises(PermissionError):aug.SampleAugment(c,42,0,0,'unused','task')
            with patch.dict(os.environ,{aug.ORACLE_ENV:aug.ORACLE_TOKEN}):
                with self.assertRaises(ValueError):aug.texture_files(d['unseen'])          # seen loader still rejects unseen
                with self.assertRaises(ValueError):aug.safe_path(d['unseen'])              # global guard unchanged
                bad=dict(c);bad['profile']='v1'
                with self.assertRaises(ValueError):aug.SampleAugment(bad,42,0,0,'unused','task')
            aug.oracle_unseen_files.cache_clear()

    def test_oracle_pool_and_v2_alignment(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            d=self.texture_dirs(Path(tmp))
            v2=config('v2');v2['texture']={'p':.3,'source':'robotwin_seen','seen_dir':d['seen']};v2['distractor']={'p':0}
            v3=copy.deepcopy(v2);v3['texture'].update(source=aug.ORACLE_SOURCE,unseen_dir=d['unseen'])
            with patch.dict(os.environ,{aug.ORACLE_ENV:aug.ORACLE_TOKEN}):
                aug.oracle_unseen_files.cache_clear()
                pools=set()
                for i in range(200):
                    a,b=aug.SampleAugment(v2,42,0,i,'unused','task'),aug.SampleAugment(v3,42,0,i,'unused','task')
                    self.assertEqual((a.geom,a.color,a.distractor_on,bool(a.textures)),(b.geom,b.color,b.distractor_on,bool(b.textures)))
                    for t in b.textures.values():pools.add('unseen' if t[...,2].mean()>t[...,0].mean() else 'seen')
                self.assertEqual(pools,{'seen','unseen'})
            aug.oracle_unseen_files.cache_clear()

    # ----------------------------- V2b -----------------------------
    @staticmethod
    def v2b_fixture(root):
        import hashlib,json,cv2
        from PIL import Image
        cut=np.zeros((10,10,4),np.uint8);cut[...,:3]=[150,30,20];cut[...,3]=255
        Image.fromarray(cut).save(root/'c.png')
        (root/'manifest.json').write_text(json.dumps({'source':'release_clean_first_head_frames','items':[{'file':'c.png','task':'other','sha256':hashlib.sha256((root/'c.png').read_bytes()).hexdigest()}]}))
        img=np.full((120,160,3),235,np.uint8);img[:25]=(200,200,225);cv2.circle(img,(110,85),10,(30,160,40),-1)
        cams=['camera_top','camera_wrist_left','camera_wrist_right']
        colors={c:{'table':np.array([235.,235,235]),'wall':np.array([200.,200,225])} for c in cams}
        cfg={'profile':'v2','teacher_uses_clean':True,'color':{'p':0},'geometric':{'p':0},
             'texture':{'p':1,'mode':'overlay','source':'procedural','regions':['table','wall']},
             'distractor':{'p':1,'placement':'v2b','library_dir':str(root),'max_count':3,'cameras':cams,'near_object_p':.5,'idle_focus_p':0}}
        return img,cams,colors,cfg

    def test_v2b_default_configs_keep_old_path(self):
        self.assertFalse(aug.SampleAugment(config('v2'),42,0,0,'unused','task').v2b_enabled())
        c=config('v2');c['texture']={'p':0,'mode':'overlay'}
        self.assertTrue(aug.SampleAugment(c,42,0,0,'unused','task').v2b_enabled())

    def test_v2b_overlay_teacher_clean_temporal_and_whole_image(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            img,cams,colors,cfg=self.v2b_fixture(Path(tmp))
            cfg['distractor']['p']=0
            t={c:torch.from_numpy(img.transpose(2,0,1).copy()) for c in cams}
            with patch.object(aug,'episode_colors',side_effect=AssertionError('overlay-only must not read HDF5')):
                s,te,fs,ft=aug.SampleAugment(cfg,42,0,3,'unused','task').apply_pair(t,{k:v.clone() for k,v in t.items()})
            for c in cams:
                self.assertTrue(torch.equal(te[c],t[c]));self.assertTrue(torch.equal(s[c],fs[c]));self.assertTrue(torch.equal(te[c],ft[c]))
                diff=(s[c].int()-t[c].int()).abs().sum(0)>0
                self.assertGreater(diff.float().mean().item(),.9)            # texture covers the whole image, objects included

    def test_overlay_formula_and_wrist_without_wall(self):
        img=np.full((40,60,3),200,np.uint8);img[20:30,20:30]=50
        tex={'table':np.full((256,256,3),100,np.uint8),'wall':np.full((256,256,3),10,np.uint8)}
        out=aug.overlay_texture(img,tex,(None,0.0,.4,3.0)).astype(float)
        lum=img.astype(float).mean(-1,keepdims=True)/img.mean()
        self.assertTrue(np.allclose(out,np.clip(.6*img+.4*100*lum,0,255).astype(np.uint8),atol=1))
        self.assertTrue(np.all(out[25,25]<out[5,5]))                       # dark object stays darker than background
        top=aug.overlay_texture(img,tex,(0.5,0.0,.5,1.0))
        self.assertLess(top[2,5].mean(),top[38,5].mean())                   # wall texture above the line
        nowall=[aug.overlay_params(aug.sample_rng(1,0,i,'w'),'camera_wrist_left',{'wrist_wall_p':0.3})[0] is None for i in range(400)]
        self.assertTrue(.6<np.mean(nowall)<.8)
        heads=[aug.overlay_params(aug.sample_rng(1,0,i,'h'),'camera_top',{})[0] for i in range(100)]
        self.assertTrue(all(.05<=y<=.35 for y in heads))

    def test_idle_arm_detection(self):
        T=10;arm=torch.zeros(T,12);grip=torch.zeros(T,2)
        arm[:,6:]=torch.linspace(0,.5,T)[:,None]                             # right arm moves, left still
        self.assertEqual(aug.detect_idle_arm({'action.arm.position':arm,'action.effector.position':grip},{}),'left')
        g2=grip.clone();g2[5:,0]=.5                                          # left gripper closes -> not idle
        self.assertIsNone(aug.detect_idle_arm({'action.arm.position':arm,'action.effector.position':g2},{}))
        both=torch.zeros(T,12)
        self.assertIsNone(aug.detect_idle_arm({'action.arm.position':both,'action.effector.position':grip},{}))
        pad=torch.zeros(T,dtype=torch.bool);pad[6:]=True;moving_tail=torch.zeros(T,12);moving_tail[6:,:6]=1;moving_tail[:,6:]=arm[:,6:]
        self.assertEqual(aug.detect_idle_arm({'action.arm.position':moving_tail,'action.effector.position':grip,'action_is_pad':pad},{}),'left')

    def test_v2b_idle_focus_cameras_and_side(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            img,cams,colors,cfg=self.v2b_fixture(Path(tmp))
            cfg['distractor'].update(p=0,idle_focus_p=1.0,max_count=4);cfg['texture']['p']=0
            t={c:torch.from_numpy(img.transpose(2,0,1).copy()) for c in cams}
            with patch.object(aug,'episode_colors',return_value=colors):
                for i in range(20):
                    a=aug.SampleAugment(cfg,42,0,i,'unused','task');a.idle_arm='left'
                    s,_,_,_=a.apply_pair(t)
                    self.assertTrue(torch.equal(s['camera_wrist_right'],t['camera_wrist_right']))   # active arm view untouched
                    changed=((s['camera_top'].int()-t['camera_top'].int()).abs().sum(0)>0).numpy()
                    self.assertFalse(changed[:,80+8:].any())   # objects in idle (left) half; only soft shadow may bleed a few px
            a=aug.SampleAugment(cfg,42,0,0,'unused','task');a.idle_arm=None
            with patch.object(aug,'episode_colors',return_value=colors):
                s,_,_,_=a.apply_pair(t)
            self.assertTrue(all(torch.equal(s[c],t[c]) for c in cams))                               # no idle arm, p=0 -> nothing

    def test_v2b_distractor_textured_and_shadowed(self):
        import cv2
        img=np.full((60,80,3),230,np.uint8)
        patch=np.zeros((10,10,4),np.uint8);patch[...,:3]=[150,30,20];patch[...,3]=255
        shadowed=aug.paste_distractors_v2b(img,[(30,20,patch,0.4)])
        self.assertLess(shadowed[30,35].mean(),229)                          # contact shadow under the object
        self.assertTrue(np.array_equal(shadowed[22,35],[150,30,20]))
        tex={'table':np.full((256,256,3),100,np.uint8)}
        both=aug.overlay_texture(shadowed,tex,(None,0.0,.4,3.0))
        self.assertFalse(np.array_equal(both[22,35],[150,30,20]))           # pasted object gets the overlay like real ones

    def test_v2b_near_object_hard_negatives(self):
        img=np.full((120,160,3),235,np.uint8);img[50:70,100:120]=(30,160,40)
        table=~((img==[30,160,40]).all(-1))
        with tempfile.TemporaryDirectory() as tmp:
            _,_,_,cfg=self.v2b_fixture(Path(tmp))
            d=cfg['distractor'];d.update(near_object_p=1.0,max_count=1)
            dist=[]
            for i in range(30):
                for x,y,p,_ in aug.plan_distractors_v2b(d,'task','camera_top',[table],img,aug.sample_rng(2,0,i,'n')):
                    dist.append(np.hypot(x+p.shape[1]/2-110,y+p.shape[0]/2-60))
            self.assertGreater(len(dist),20);self.assertLess(np.median(dist),40)


    def test_library_reproducible(self):
        import hashlib,json,h5py,cv2
        builder=module('library_builder',Path(__file__).resolve().parent/'build_distractors.py')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs').mkdir();raw=root/'episode0.hdf5'
            image=np.full((240,320,3),220,np.uint8);image[100:116,100:116]=[20,80,220]
            encoded=cv2.imencode('.png',image)[1].tobytes()
            with h5py.File(raw,'w') as f:f.create_dataset('observation/head_camera/rgb',data=np.array([encoded],dtype=f'S{len(encoded)}'))
            (root/'configs/clean_episodes_fixture.manifest.json').write_text(json.dumps({'episodes':[{'task':'fixture','episode':0,'path':'episode0.hdf5','sha256':hashlib.sha256(raw.read_bytes()).hexdigest()}]}))
            builder.build(root,root/'one',SOURCE);builder.build(root,root/'two',SOURCE)
            self.assertEqual((root/'one/manifest.json').read_bytes(),(root/'two/manifest.json').read_bytes())
            self.assertGreater(len(json.loads((root/'one/manifest.json').read_text())['items']),0)

    def test_all_2500(self):
        index=aug.seen_index(os.environ['LINGBOT_ROOT'])
        self.assertEqual(len(index),2500)
        self.assertEqual(len({x[2] for x in index.values()}),50)


# ----------------------------- V4 occlusion -----------------------------
REPO=Path(__file__).resolve().parent.parent
PRE_V4='a03df8e5cb98ec09f8b5283d74b5349bd7ec94ff'   # main at the V4 branch point (augment.py blob 5601d51)
V4_OCCLUSION='539b28412669e7a11d17416335eca0b4d523fdcf'   # V4 Cutout before the photometric degradations
V4_PHOTOMETRIC='3985627f76e8a887c3a715db6991a42eb8dfb306'   # V4 before the V4b global texture mode
CAMS=('camera_top','camera_wrist_left','camera_wrist_right')


def profile(name):
    import yaml
    return yaml.safe_load((REPO/'Training/configs'/f'{name}.yaml').read_text())


def feature_harness(utils):
    """Same minimal FeatureTransform as test_feature_transform_inference_and_labels."""
    from types import SimpleNamespace
    f=utils.FeatureTransform.__new__(utils.FeatureTransform)
    f.org_features={'actions':['action.arm']};f.actions_convert_from_state={}
    f.actions=['action.arm'];f.action_subtract_state={'action.arm':True};f.action_relative_type={}
    f.chunk_size=2;f.normalizer=None;f.return_item_befor_padding=False
    f.model_config=SimpleNamespace(max_state_dim=2,max_action_dim=2)
    f.disabled_image_features=False;f.image_augment=False;f.use_depth_align=True;f.use_future_image=False
    f.feature_config=SimpleNamespace(images=['camera_top']);f.tokenizer=None
    f.processor=SimpleNamespace(image_processor=lambda x:{'pixel_values':x.float()/127.5-1})
    f.convert_features=lambda item,w_action:copy.deepcopy(item)
    f.pad_and_concat=lambda item,w_action:{'state':item['observation.state.arm'],'action':item['action.arm'],'image':{'camera_top':fixture()},'prompt':item['task'],'action_is_pad':torch.zeros(2),'state_joint_mask':torch.ones(2),'action_joint_mask':torch.ones(2),'chunk_joint_mask':torch.ones(2,2)}
    return f


def git_module(commit,name,root):
    import subprocess
    text=subprocess.run(['git','-C',str(REPO),'show',f'{commit}:Augmentation/augment.py'],check=True,capture_output=True).stdout
    (root/f'{name}.py').write_bytes(text);return module(name,root/f'{name}.py')


class V4Case(unittest.TestCase):
    """Shared fixtures for the V4 tests (no tests of its own)."""
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name);_,_,cls.colors,cls.v2b_overlay=Contracts.v2b_fixture(cls.root)   # fixture distractor library
        cls.v4=profile('finetune_v4_occlusion')['data']['aug']
        cls.v4b=profile('finetune_v4b_global_texture')['data']['aug']
        cls.v2b=profile('finetune_v2b')['data']['aug'];cls.v2b['distractor']['library_dir']=str(cls.root)

    @staticmethod
    def frames(shift):
        import cv2
        out={}
        for k,c in enumerate(CAMS):
            img=np.full((120,160,3),235,np.uint8);img[:25]=(200,200,225);cv2.circle(img,(110-shift-10*k,85),10,(30,160,40),-1)
            out[c]=torch.from_numpy(img.transpose(2,0,1).copy())
        return out

    @staticmethod
    def actions(kind):
        T=10;arm=torch.zeros(T,14);grip=torch.zeros(T,2);ramp=torch.linspace(0,.5,T)[:,None]
        if kind in ('left','none'):arm[:,7:]=ramp                            # right arm moves
        if kind in ('right','none'):arm[:,:7]=ramp                           # left arm moves
        return {'action.arm.position':arm,'action.effector.position':grip}

    def run_pair(self,mod,cfg,index,kind,prefixed=False):
        from unittest.mock import patch
        with patch.object(mod,'episode_colors',return_value=self.colors):
            obj=mod.SampleAugment(copy.deepcopy(cfg),42,3,index,'unused','task')
            obj.observe_actions(self.actions(kind))
            swap=str(obj.rng.choice(['a','b','c','d']))                       # instruction-swap draw, as in utils.apply
            cur,fut=self.frames(0),self.frames(4)
            if prefixed:cur,fut=({f'observation.images.{k}':v for k,v in d.items()} for d in (cur,fut))
            return obj,swap,obj.apply_pair(cur,fut)


class V4Occlusion(V4Case):
    def test_v4_bitwise_pre_v4_configs(self):
        import subprocess
        try:old,occ=git_module(PRE_V4,'aug_pre_v4',self.root),git_module(V4_OCCLUSION,'aug_v4_occlusion',self.root)
        except (OSError,subprocess.CalledProcessError) as e:self.fail(f'pre-V4 augment.py required for bitwise regression: {e}')
        v2=config('v2');v2.update(color={'p':.5},geometric={'p':.5},texture={'p':.5,'source':'procedural'},distractor={'p':.5,'library_dir':str(self.root),'max_count':2})
        off={op:{'p':0} for op in ('temperature','motion_blur','jpeg')}
        occlusion_only={k:v for k,v in self.v4.items() if k!='photometric'}
        cases=(('v1',config('v1'),24,old),('v1-defaults',{'profile':'v1'},24,old),('v2',v2,16,old),('finetune_v2b',self.v2b,30,old),
               ('v1+photometric-off',dict(config('v1'),photometric=off),12,old),('finetune_v2b+photometric-empty',dict(self.v2b,photometric={}),12,old),
               ('v4-occlusion-only',occlusion_only,18,occ))                  # photometric absent: V4 Cutout unchanged too
        for name,cfg,n,reference in cases:
            seen=set()
            for i in range(n):
                kind=('left','right','none')[i%3];prefixed=name.startswith(('finetune_v2b','v4')) and i%2==1
                a,sa,oa=self.run_pair(reference,cfg,i,kind,prefixed);b,sb,ob=self.run_pair(aug,cfg,i,kind,prefixed)
                self.assertEqual((sa,a.idle_arm,a.geom,a.color,a.distractor_on,sorted(a.textures)),(sb,b.idle_arm,b.geom,b.color,b.distractor_on,sorted(b.textures)),(name,i))
                for x,y in zip(oa,ob):                                       # students, teachers, future students, future teachers
                    self.assertEqual(set(x),set(y))
                    for k in x:self.assertTrue(torch.equal(x[k],y[k]),(name,i,k))
                self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)
                seen|={f for f,on in (('geom',b.geom),('color',b.color),('texture',b.textures),('distractor',b.distractor_on),('idle',b.idle_arm)) if on}
            if name=='finetune_v2b':self.assertEqual(seen,{'geom','color','texture','distractor','idle'})
            if name=='v4-occlusion-only':self.assertTrue({'geom','color','idle'}<=seen)

    def test_v4_fill_shape_area(self):
        import cv2
        base=np.random.default_rng(0).integers(0,256,(240,320,3)).astype(np.uint8)
        vertices={'rect':4,'ellipse':64,'rounded_rect':36};density={'rect':(.94,1),'ellipse':(.72,.8),'rounded_rect':(.88,.99)}
        for shape in aug.OCCLUSION_SHAPES:
            for mode in aug.OCCLUSION_FILLS:
                oc=aug.occlusion_config(dict(self.v4['occlusion'],p=1,count=[1,1],shapes=[shape],rotation_deg=0,fill={'mode_p':{mode:1.0},'dark_value':[0,60]}))
                for i in range(25):
                    blocks=aug.plan_occlusion(oc,aug.sample_rng(5,0,i,shape+mode),240,320);(outline,m,value,_),=blocks
                    out=aug.occlude(base,blocks);alpha=aug.occlusion_alpha(outline,240,320);inner=alpha==1
                    ring=cv2.dilate(inner.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
                    self.assertEqual((m,len(outline)),(mode,vertices[shape]))
                    self.assertTrue(np.array_equal(out[alpha==0],base[alpha==0]))                 # untouched outside the block
                    self.assertFalse((((alpha>0)&(alpha<1))&~ring).any())                         # at most 1 px anti-aliasing
                    self.assertTrue(.02*.97<=alpha.mean()<=.1*1.03,alpha.mean())                  # area fraction
                    px=out[inner]
                    if mode=='dark':self.assertTrue(0<=value<=60 and np.all(px==value))          # solid R=G=B
                    else:self.assertTrue(px.std()>60 and px.min()<10 and px.max()>245 and abs(px.mean()-127.5)<10)
                    ys,xs=np.nonzero(alpha>0);w,h=np.ptp(xs)+1,np.ptp(ys)+1
                    self.assertTrue(density[shape][0]<=alpha.sum()/(w*h)<=density[shape][1],shape)
                    self.assertTrue(.5/1.1<=w/h<=2*1.1)                                          # aspect at rotation 0
        oc=aug.occlusion_config(dict(self.v4['occlusion'],p=1,shapes=['rect']))
        plans=[aug.plan_occlusion(oc,aug.sample_rng(6,0,i,'r'),240,320) for i in range(200)]
        edges=[(b[0][1]-b[0][0])*(320,240) for p in plans for b in p]                             # first rect edge in pixels
        angles=[abs(np.degrees(np.arctan2(dy,dx))) for dx,dy in edges]
        self.assertEqual({len(p) for p in plans},{1,2,3})
        self.assertTrue(max(angles)<=15+1e-6 and max(angles)>12)

    def test_v4_students_only_temporal_and_no_masks(self):
        from unittest.mock import patch
        boom=AssertionError('V4 must not estimate colours, segment or paste objects')
        changed=0
        with patch.object(aug,'episode_colors',side_effect=boom),patch.object(aug,'region_mask',side_effect=boom),\
             patch.object(aug,'shadow_region_mask',side_effect=boom),patch.object(aug,'distractor_library',side_effect=boom):
            for i in range(30):
                obj=aug.SampleAugment(copy.deepcopy(self.v4),42,0,i,'unused','task');obj.observe_actions(self.actions(('left','right','none')[i%3]))
                cur=self.frames(0);s,t,fs,ft=obj.apply_pair(cur,{k:v.clone() for k,v in cur.items()})
                focus=obj.occlusion_focus()
                for c in CAMS:
                    im=aug.uint8_hwc(cur[c]);teacher=aug.tensor_image(aug.geometry(im,obj.geom) if obj.geom else im,cur[c])
                    self.assertTrue(torch.equal(t[c],teacher) and torch.equal(ft[c],teacher))   # teachers never occluded
                    self.assertTrue(torch.equal(s[c],fs[c]))                                     # same blocks on future frame
                    blocks=obj.occlusion_blocks(c,120,160,focus);changed+=bool(blocks)
                obj=aug.SampleAugment(copy.deepcopy(self.v4),42,0,i,'unused','task')
                s,_,fs,_=obj.apply_pair(self.frames(0),self.frames(6))                          # moving scene, same blocks
                for c in CAMS:
                    for outline,_,_,_ in obj.occlusion_blocks(c,120,160,obj.occlusion_focus()):
                        inner=torch.from_numpy(aug.occlusion_alpha(outline,120,160)==1)
                        self.assertTrue(torch.equal(s[c][:,inner],fs[c][:,inner]))
        self.assertTrue(20<changed<70)                                                           # p=0.5 over 90 camera views

    def test_v4_policy_eval_and_labels(self):
        from unittest.mock import patch
        from lingbotvla.data.vla_data import utils
        cfg=dict(copy.deepcopy(self.v4),color={'p':0},geometric={'p':0});cfg['occlusion']['p']=1
        item={'action.arm':torch.full((2,2),2.),'observation.state.arm':torch.ones(2),'action.arm_is_pad':torch.zeros(2),'task':'original'}
        def context():
            c=aug.SampleAugment(copy.deepcopy(cfg),42,1,2,'unused','task');c.seen=['original'];return c
        with patch.object(utils,'compute_image_token_count',return_value=10), patch.object(utils,'prepare_language',side_effect=lambda model,tokenizer,b:(b['prompt'],None)):
            baseline=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True)
            evaluated=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True,aug_context=context())
            for key in ('images','pil_images','state'):self.assertTrue(torch.equal(baseline[key],evaluated[key]),key)
            clean=feature_harness(utils).apply(copy.deepcopy(item))
            trained=feature_harness(utils).apply(copy.deepcopy(item),aug_context=context())
        for key in ('actions','state','pil_images'):self.assertTrue(torch.equal(clean[key],trained[key]),key)   # labels, state, depth teacher
        self.assertEqual((evaluated['lang_tokens'],trained['lang_tokens']),('original','original'))
        self.assertFalse(torch.equal(clean['images'],trained['images']))                                        # student occluded

    def test_v4_rng_isolation(self):
        occ=copy.deepcopy(self.v4['occlusion']);occ['p']=1;occ['bias'].update(idle_focus_p=.5,gripper_front_p=.5)
        for name,base in (('v1',config('v1')),('finetune_v2b',self.v2b)):
            for i in range(18):
                kind=('left','right','none')[i%3]
                a,sa,oa=self.run_pair(aug,base,i,kind);b,sb,ob=self.run_pair(aug,dict(base,occlusion=occ),i,kind)
                self.assertEqual((sa,a.geom,a.color,a.noise_seed,a.distractor_on,sorted(a.textures)),(sb,b.geom,b.color,b.noise_seed,b.distractor_on,sorted(b.textures)),(name,i))
                for k in a.textures:self.assertTrue(np.array_equal(a.textures[k],b.textures[k]))
                self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)
                focus=b.occlusion_focus()
                for c in CAMS:
                    self.assertTrue(torch.equal(oa[1][c],ob[1][c]) and torch.equal(oa[3][c],ob[3][c]))       # teachers identical
                    blocks=b.occlusion_blocks(c,120,160,focus);self.assertTrue(blocks)
                    for x,y in ((oa[0][c],ob[0][c]),(oa[2][c],ob[2][c])):                                  # Cutout is a pure post-process
                        self.assertTrue(torch.equal(aug.tensor_image(aug.occlude(aug.uint8_hwc(x),blocks),x),y))

    def test_v4_bias_regions(self):
        oc=copy.deepcopy(self.v4['occlusion']);x0,y0,x1,y1=oc['bias']['wrist_front_region'];hy0,hy1=oc['bias']['head_region_y']
        def plan(bias,idle,p=1,n=150):
            cfg={'profile':'v1','color':{'p':0},'geometric':{'p':0},'occlusion':dict(oc,p=p,bias=dict(oc['bias'],**bias))}
            centres,blocks={c:[] for c in CAMS},[]
            for i in range(n):
                a=aug.SampleAugment(cfg,7,0,i,'unused','task');a.idle_arm=idle;focus=a.occlusion_focus()
                for c in CAMS:
                    bs=a.occlusion_blocks(c,240,320,focus);blocks.append(bs);centres[c]+=[b[0].mean(0) for b in bs]
            return {c:np.array(v) for c,v in centres.items()},blocks
        inside=lambda q:(q[:,0]>=x0)&(q[:,0]<=x1)&(q[:,1]>=y0)&(q[:,1]<=y1)
        for idle,other in (('left','right'),('right','left')):
            q,_=plan({'idle_focus_p':1,'gripper_front_p':1},idle)
            head=q['camera_top'];self.assertTrue(np.all(head[:,0]<=.5) if idle=='left' else np.all(head[:,0]>=.5))
            self.assertTrue(np.all((head[:,1]>=hy0)&(head[:,1]<=hy1)))
            self.assertTrue(np.all(inside(q[f'camera_wrist_{idle}'])))
            free=q[f'camera_wrist_{other}'];self.assertGreater((free[:,0]<x0).mean(),.1)              # active wrist: no bias at all
        q,_=plan({'idle_focus_p':0,'gripper_front_p':0},'left')
        self.assertTrue(.35<(q['camera_top'][:,0]<.5).mean()<.65 and (q['camera_top'][:,1]<hy0).mean()>.1)
        for c in CAMS[1:]:self.assertGreater((q[c][:,0]<x0).mean(),.1)
        q,_=plan({'idle_focus_p':1,'gripper_front_p':1},None)                                             # no idle arm: gripper front only
        self.assertTrue(all(np.all(inside(q[c])) for c in CAMS[1:]) and .35<(q['camera_top'][:,0]<.5).mean()<.65)
        _,unbiased=plan({'idle_focus_p':0,'gripper_front_p':0},'left',p=.5);_,biased=plan({'idle_focus_p':1,'gripper_front_p':1},'left',p=.5)
        self.assertEqual([len(b) for b in unbiased],[len(b) for b in biased])                             # presence/count follow p only
        for u,v in zip(unbiased,biased):
            for (ou,*fu),(ov,*fv) in zip(u,v):self.assertTrue(fu==fv and np.allclose(ou-ou.mean(0),ov-ov.mean(0)))  # bias only moves
        for focus_p,expected in ((.3,'left'),(0,None)):
            a=aug.SampleAugment({'profile':'v1','occlusion':dict(oc,bias=dict(oc['bias'],idle_focus_p=focus_p))},1,0,0,'unused','task')
            a.observe_actions(self.actions('left'));self.assertEqual(a.idle_arm,expected)

    def test_v4_invalid_config_rejected(self):
        good=self.v4['occlusion']
        bad=[{'shapes':['star']},{'shapes':[]},{'shapes':['rect','rect']},{'area':[.1,.02]},{'area':[0,.1]},{'area':[.1,.9]},
             {'aspect':[0,2]},{'aspect':[2,.5]},{'count':[0,2]},{'count':[3,1]},{'count':[1,2.5]},{'p':1.2},{'p':-.1},{'p':True},
             {'rotation_deg':-5},{'rotation_deg':120},{'cameras':['camera_head']},{'cameras':'camera_top'},{'areas':[.02,.1]},
             {'fill':{'mode_p':{'dark':.7,'noise':.2}}},{'fill':{'mode_p':{'blur':1}}},{'fill':{'dark_value':[0,300]}},{'fill':{'dark_value':[60,0]}},
             {'bias':{'idle_focus_p':1.5}},{'bias':{'gripper_front_p':-1}},{'bias':{'head_region_y':[.8,.3]}},{'bias':{'head_region_y':[0,1.2]}},
             {'bias':{'wrist_front_region':[.5,.2,.4,.9]}},{'bias':{'wrist_front_region':[.1,.2,.9]}},{'bias':{'idle':.3}}]
        for change in bad:
            c=copy.deepcopy(good)
            for k,v in change.items():
                if isinstance(v,dict):c[k].update(v)
                else:c[k]=v
            with self.assertRaises(ValueError,msg=change):aug.occlusion_config(c)
            with self.assertRaises(ValueError,msg=change):aug.SampleAugment({'profile':'v1','occlusion':c},1,0,0,'unused','task')
        self.assertIsNone(aug.occlusion_config(None));self.assertIsNone(aug.occlusion_config(dict(good,p=0)))
        self.assertIsNotNone(aug.occlusion_config(good))

    def test_v4_profile_differs_only_in_v4_keys(self):
        import yaml
        from string import Template
        def flat(d,prefix=''):
            out={}
            for k,v in d.items():out.update(flat(v,f'{prefix}{k}.') if isinstance(v,dict) else {f'{prefix}{k}':v})
            return out
        v2b,v4=flat(profile('finetune_v2b')),flat(profile('finetune_v4_occlusion'))
        diff={k for k in v2b.keys()|v4.keys() if v2b.get(k,KeyError)!=v4.get(k,KeyError)}
        occ={k for k in diff if k.startswith(('data.aug.occlusion.','data.aug.photometric.'))}
        # Besides texture.p and distractor.p, V2b idle focus pastes objects even at distractor.p=0 and
        # library_dir would require DISTRACTOR_LIBRARY, so both are disabled as well.
        self.assertEqual(diff-occ,{'data.aug.texture.p','data.aug.distractor.p','data.aug.distractor.idle_focus_p','data.aug.distractor.library_dir'})
        self.assertEqual((v4['data.aug.texture.p'],v4['data.aug.distractor.p'],v4['data.aug.distractor.idle_focus_p']),(0,0,0))
        self.assertNotIn('data.aug.distractor.library_dir',v4)
        self.assertEqual(profile('finetune_v4_occlusion')['data']['aug']['occlusion'],
            {'p':.5,'cameras':list(CAMS),'count':[1,3],'area':[.02,.1],'aspect':[.5,2.],'shapes':['rect','ellipse','rounded_rect'],'rotation_deg':15,
             'fill':{'mode_p':{'dark':.7,'noise':.3},'dark_value':[0,60]},
             'bias':{'idle_focus_p':.3,'gripper_front_p':.3,'head_region_y':[.3,1.],'wrist_front_region':[.3,.15,.95,.85]}})
        self.assertEqual(profile('finetune_v4_occlusion')['data']['aug']['photometric'],
            {'temperature':{'p':.3,'shift':[-.15,.15]},'motion_blur':{'p':.15,'length':[3,7],'angle_deg':[0,180]},'jpeg':{'p':.3,'quality':[40,90]}})
        self.assertEqual(v4['data.aug.color.brightness'],[.75,1.1])
        self.assertIsNotNone(aug.occlusion_config(self.v4['occlusion']));self.assertIsNotNone(aug.photometric_config(self.v4['photometric']))
        self.assertNotIn('DISTRACTOR_LIBRARY',(REPO/'Training/configs/finetune_v4_occlusion.yaml').read_text())
        env={k:'/x' for k in ('MODEL_PATH','TOKENIZER_PATH','MOGE_PATH','RESUME_CHECKPOINT','REPO_ROOT','RUN_DIR')}
        Template(yaml.safe_dump(profile('finetune_v4_occlusion'))).substitute(env)                        # prepare.py expansion
        self.assertTrue((REPO/'Training/configs/finetune_v4_occlusion.PENDING_ORGANIZER_CONFIRMATION').is_file())
        self.assertIn("'finetune_v4_occlusion'",(REPO/'Training/prepare.py').read_text())



# ----------------------------- V4 photometric -----------------------------
OPS=('temperature','motion_blur','jpeg')


class Degraded(Dataset):
    """Photometric-only V1 samples for the worker determinism check (fork inherits cfg)."""
    def __init__(self,cfg):self.cfg=cfg
    def __len__(self):return 8
    def __getitem__(self,index):
        image=torch.from_numpy(np.random.default_rng(index).integers(0,256,(3,120,160)).astype(np.uint8))
        return aug.SampleAugment(copy.deepcopy(self.cfg),42,3,index,'unused','task').apply_pair({'camera_top':image})[0]['camera_top']


class V4Photometric(V4Case):
    def only(self,op,**params):
        """V1 config with one degradation always on and nothing else."""
        return {'profile':'v1','color':{'p':0},'geometric':{'p':0},'photometric':{op:dict(self.v4['photometric'][op],p=1,**params)}}

    def sampled(self,n=400):
        return [aug.SampleAugment(copy.deepcopy(self.v4),42,0,i,'unused','task').degradation for i in range(n)]

    def deterministic(self,cfg):
        """Same sample twice in-process and through 0/2 DataLoader workers is bitwise identical."""
        image=self.frames(0)
        a,b=(aug.SampleAugment(copy.deepcopy(cfg),42,3,5,'unused','task').apply_pair(image) for _ in range(2))
        for x,y in zip(a,b):self.assertTrue(all(torch.equal(x[k],y[k]) for k in x))
        self.assertFalse(torch.equal(a[0]['camera_top'],image['camera_top']))
        runs=[torch.cat(list(DataLoader(Degraded(cfg),batch_size=2,num_workers=w)),0) for w in (0,2)]
        self.assertTrue(torch.equal(*runs))

    def test_v4p_temperature(self):
        grey=np.full((24,32,3),128,np.uint8)
        for t in (-.15,-.07,0.,.05,.15):
            out=aug.degrade(grey,{'temperature':t})
            self.assertTrue(np.array_equal(out[...,1],grey[...,1]) and np.all(out==out[0,0]))          # G unchanged, uniform
            r,b=(int(out[0,0,k]) for k in (0,2))
            self.assertEqual((r,b),(round(128*(1+t)),round(128*(1-t))))
            self.assertAlmostEqual(r/b,(1+t)/(1-t),delta=.02)                                          # R/B follows t
        ramp=np.repeat(np.arange(256,dtype=np.uint8)[None,:,None],3,2)
        warm,cool=aug.degrade(ramp,{'temperature':.15}),aug.degrade(ramp,{'temperature':-.15})
        for out in (warm,cool):self.assertTrue(out.dtype==np.uint8 and np.array_equal(out[...,1],ramp[...,1]))
        self.assertTrue(np.array_equal(warm,np.clip(np.rint(ramp*np.float32([1.15,1,.85])),0,255).astype(np.uint8)))
        self.assertEqual((int(warm[0,-1,0]),int(cool[0,-1,2])),(255,255))                             # saturates, never wraps
        self.assertTrue(np.all(warm[...,0]>=ramp[...,0]) and np.all(warm[...,2]<=ramp[...,2]))
        self.assertTrue(np.all(cool[...,0]<=ramp[...,0]) and np.all(cool[...,2]>=ramp[...,2]))
        shifts=[d['temperature'] for d in self.sampled() if 'temperature' in d]
        self.assertTrue(.22<len(shifts)/400<.38 and -.15<=min(shifts)<-.13 and .13<max(shifts)<=.15)

    def test_v4p_motion_blur(self):
        for taps in range(1,16):
            for angle in (0.,17.,45.,90.,123.4,179.9):
                k=aug.motion_kernel(taps,angle).astype(np.float64);c=k.shape[0]//2
                self.assertTrue(k.shape[0]==k.shape[1] and k.shape[0]%2==1 and np.all(k>=0))
                self.assertAlmostEqual(k.sum(),1,places=6)                                               # normalised
                ys,xs=np.mgrid[:k.shape[0],:k.shape[1]]-c
                self.assertAlmostEqual((k*xs).sum(),0,places=5);self.assertAlmostEqual((k*ys).sum(),0,places=5)
                a=np.radians(angle);along,across=xs*np.cos(a)-ys*np.sin(a),xs*np.sin(a)+ys*np.cos(a)
                var=(k*along**2).sum();self.assertTrue((taps**2-1)/12-1e-6<=var<=(taps**2-1)/12+.5,(taps,angle))   # length
                self.assertLessEqual((k*across**2).sum(),.25+1e-6)                                     # a line, not a disc
                if taps>2:self.assertGreater(var,4*(k*across**2).sum())                                # along the angle
        for taps in (3,5,7):
            for angle,line in ((0.,lambda k:k[k.shape[0]//2]),(90.,lambda k:k[:,k.shape[0]//2])):
                k=aug.motion_kernel(taps,angle);self.assertAlmostEqual(float(line(k).sum()),1,places=6)
                self.assertTrue(np.allclose(line(k)[line(k)>0],1/taps) and (line(k)>0).sum()==taps)
        for width,taps in ((320,5),(160,3),(640,10)):                                                  # length scales with width
            dot=np.zeros((48,width,3),np.uint8);dot[24,width//2]=250
            row=aug.degrade(dot,{'motion_blur':(5,0.)})[24,:,0]
            self.assertEqual(int((row>0).sum()),taps+1-taps%2)                                         # even: half-weight ends
            self.assertTrue(np.array_equal(aug.degrade(dot,{'motion_blur':(5,0.)}),
                                           __import__('cv2').filter2D(dot,-1,aug.motion_kernel(taps,0.),borderType=4)))
        draws=[d['motion_blur'] for d in self.sampled() if 'motion_blur' in d]
        self.assertTrue(.09<len(draws)/400<.21)
        self.assertEqual({length for length,_ in draws},{3,4,5,6,7})
        self.assertTrue(all(0<=angle<180 for _,angle in draws) and max(a for _,a in draws)>150 and min(a for _,a in draws)<30)
        self.deterministic(self.only('motion_blur'))

    def test_v4p_jpeg(self):
        import cv2
        qualities=[d['jpeg'] for d in self.sampled() if 'jpeg' in d]
        self.assertTrue(.22<len(qualities)/400<.38 and all(isinstance(q,int) for q in qualities))
        self.assertTrue(min(qualities)>=40 and max(qualities)<=90 and min(qualities)<45 and max(qualities)>85)
        image=np.random.default_rng(1).integers(0,256,(120,160,3)).astype(np.uint8)
        for q in (40,65,90):
            out=aug.degrade(image,{'jpeg':q})
            self.assertEqual((out.shape,out.dtype),(image.shape,np.uint8));self.assertFalse(np.array_equal(out,image))
            self.assertTrue(np.array_equal(out,aug.degrade(image,{'jpeg':q})))
        red=np.zeros((48,64,3),np.uint8);red[:]=(200,30,30)
        self.assertTrue(np.all(np.abs(aug.jpeg_roundtrip(red,40).mean((0,1))-(200,30,30))<4))              # R stays R
        def residual(channel):                                                                          # chroma is subsampled:
            im=np.full((64,64,3),128,np.uint8);im[...,channel]=np.where(np.indices((64,64)).sum(0)%2,200,56)
            return np.abs(aug.jpeg_roundtrip(im,90)[...,channel].astype(int)-im[...,channel]).mean()
        self.assertLess(residual(0)+5,residual(2))                                                      # R carries more luma than B
        coarse=lambda q:np.abs(aug.degrade(image,{'jpeg':q}).astype(int)-image).mean()
        self.assertGreater(coarse(40),coarse(90))
        self.deterministic(self.only('jpeg'))

    def test_v4p_order_students_temporal_policy_eval(self):
        from unittest.mock import patch
        from lingbotvla.data.vla_data import utils
        on={op:dict(self.v4['photometric'][op],p=1) for op in OPS}
        v4=dict(copy.deepcopy(self.v4),color={**self.v4['color'],'p':1},geometric={**self.v4['geometric'],'p':1},photometric=on)
        v4['occlusion']['p']=1
        v1=dict(config('v1'),photometric=on,occlusion=v4['occlusion'])
        image=np.random.default_rng(2).integers(0,256,(120,160,3)).astype(np.uint8)
        warm=np.clip(np.rint(image*np.float32([1.1,1,.9])),0,255).astype(np.uint8)
        blurred=__import__('cv2').filter2D(warm,-1,aug.motion_kernel(4,30.),borderType=4)              # 7 px at 320 -> 4 taps at 160
        self.assertTrue(np.array_equal(aug.degrade(image,{'temperature':.1,'motion_blur':(7,30.),'jpeg':50}),aug.jpeg_roundtrip(blurred,50)))
        for name,cfg in (('v1',v1),('v4',v4)):
            for i in range(9):
                obj,_,(s,t,fs,ft)=self.run_pair(aug,cfg,i,('left','right','none')[i%3])
                self.assertEqual(set(obj.degradation),set(OPS))
                focus,cur,fut=obj.occlusion_focus(),self.frames(0),self.frames(4)
                for c in CAMS:
                    blocks=obj.occlusion_blocks(c,120,160,focus)
                    for frame,student,teacher in ((cur,s,t),(fut,fs,ft)):
                        geom=aug.geometry(aug.uint8_hwc(frame[c]),obj.geom)
                        # geometry -> colour -> temperature -> motion blur -> JPEG -> Cutout
                        expected=aug.occlude(aug.degrade(aug.color_image(geom,obj.color,obj.noise_seed),obj.degradation),blocks)
                        self.assertTrue(torch.equal(student[c],aug.tensor_image(expected,frame[c])),(name,i,c))
                        self.assertTrue(torch.equal(teacher[c],aug.tensor_image(geom,frame[c])))     # teacher: geometry only
                    later=np.zeros((120,160),bool)
                    for outline,mode,value,_ in blocks[::-1]:                                        # fill exact after degradation
                        alpha=aug.occlusion_alpha(outline,120,160)
                        if mode=='dark':self.assertTrue(np.all(aug.uint8_hwc(s[c])[(alpha==1)&~later]==value))
                        later|=alpha>0
                obj=aug.SampleAugment(copy.deepcopy(cfg),42,3,i,'unused','task');same=self.frames(0)
                s,_,fs,_=obj.apply_pair(same,{k:v.clone() for k,v in same.items()})
                self.assertTrue(all(torch.equal(s[c],fs[c]) for c in CAMS))                          # one parameter set per sample
                prefixed=aug.SampleAugment(copy.deepcopy(cfg),42,3,i,'unused','task').apply_pair({f'observation.images.{k}':v for k,v in same.items()})[0]
                self.assertTrue(all(torch.equal(s[c],prefixed[f'observation.images.{c}']) for c in CAMS))   # applied once
        cfg=dict(copy.deepcopy(self.v4),color={'p':0},geometric={'p':0},photometric=on);cfg['occlusion']['p']=0
        item={'action.arm':torch.full((2,2),2.),'observation.state.arm':torch.ones(2),'action.arm_is_pad':torch.zeros(2),'task':'original'}
        def context():
            c=aug.SampleAugment(copy.deepcopy(cfg),42,1,2,'unused','task');c.seen=['original'];return c
        with patch.object(utils,'compute_image_token_count',return_value=10), patch.object(utils,'prepare_language',side_effect=lambda model,tokenizer,b:(b['prompt'],None)):
            baseline=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True)
            evaluated=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True,aug_context=context())
            for key in ('images','pil_images','state'):self.assertTrue(torch.equal(baseline[key],evaluated[key]),key)
            clean=feature_harness(utils).apply(copy.deepcopy(item))
            trained=feature_harness(utils).apply(copy.deepcopy(item),aug_context=context())
        for key in ('actions','state','pil_images'):self.assertTrue(torch.equal(clean[key],trained[key]),key)     # labels, state, depth teacher
        self.assertEqual((evaluated['lang_tokens'],trained['lang_tokens']),('original','original'))
        self.assertFalse(torch.equal(clean['images'],trained['images']))                                          # student degraded

    def test_v4p_rng_isolation(self):
        on={op:dict(self.v4['photometric'][op],p=1) for op in OPS}
        bases=(('v1',config('v1')),('finetune_v2b',self.v2b),('v4',{k:v for k,v in self.v4.items() if k!='photometric'}))
        for name,base in bases:
            for i in range(12):
                kind=('left','right','none')[i%3]
                a,sa,oa=self.run_pair(aug,base,i,kind);b,sb,ob=self.run_pair(aug,dict(base,photometric=on),i,kind)
                self.assertEqual((sa,a.idle_arm,a.geom,a.color,a.noise_seed,a.distractor_on,sorted(a.textures)),
                                 (sb,b.idle_arm,b.geom,b.color,b.noise_seed,b.distractor_on,sorted(b.textures)),(name,i))
                self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)
                self.assertEqual((a.degradation,set(b.degradation)),({},set(OPS)))
                self.assertEqual(b.degradation,aug.photometric_params(aug.photometric_config(on),aug.sample_rng(42,3,i,'photometric')))   # own stream
                if a.occlusion is not None:
                    self.assertEqual(a.occlusion_focus(),b.occlusion_focus())
                    for c in CAMS:
                        x,y=a.occlusion_blocks(c,120,160,a.occlusion_focus()),b.occlusion_blocks(c,120,160,b.occlusion_focus())
                        self.assertEqual([f for _,*f in x],[f for _,*f in y])
                        self.assertTrue(all(np.array_equal(u[0],v[0]) for u,v in zip(x,y)))
                for c in CAMS:
                    self.assertTrue(torch.equal(oa[1][c],ob[1][c]) and torch.equal(oa[3][c],ob[3][c]))           # teachers identical
                    if a.occlusion is None:                                                                  # degradation is a pure post-process
                        for x,y in ((oa[0][c],ob[0][c]),(oa[2][c],ob[2][c])):
                            self.assertTrue(torch.equal(aug.tensor_image(aug.degrade(aug.uint8_hwc(x),b.degradation),x),y))
        full=[aug.photometric_params(aug.photometric_config(on),aug.sample_rng(42,0,i,'photometric')) for i in range(200)]
        for p in (.3,.7):                                                                                     # one p never shifts another op
            cfg={op:dict(on[op],p=p if op=='temperature' else on[op]['p']) for op in OPS}
            for f,d in zip(full,(aug.photometric_params(aug.photometric_config(cfg),aug.sample_rng(42,0,i,'photometric')) for i in range(200))):
                self.assertEqual({k:v for k,v in f.items() if k!='temperature'},{k:v for k,v in d.items() if k!='temperature'})
                if 'temperature' in d:self.assertEqual(d['temperature'],f['temperature'])

    def test_v4p_invalid_config_rejected(self):
        good=self.v4['photometric']
        bad=[{'temperature':{'p':1.5}},{'temperature':{'p':-.1}},{'temperature':{'p':True}},{'temperature':{'shift':[-.15,.15]}},
             {'temperature':{'p':.3,'shift':[.15,-.15]}},{'temperature':{'p':.3,'shift':[-.6,.1]}},{'temperature':{'p':.3,'shift':[-.1]}},
             {'temperature':{'p':.3,'gain':.1}},{'temperature':.3},
             {'motion_blur':{'p':.15,'length':[0,7]}},{'motion_blur':{'p':.15,'length':[3,40]}},{'motion_blur':{'p':.15,'length':[3.5,7]}},
             {'motion_blur':{'p':.15,'length':[7,3]}},{'motion_blur':{'p':.15,'angle_deg':[-10,180]}},{'motion_blur':{'p':.15,'angle_deg':[0,270]}},
             {'motion_blur':{'p':.15,'angle_deg':[90,0]}},{'motion_blur':{'p':.15,'kernel':'box'}},
             {'jpeg':{'p':.3,'quality':[0,90]}},{'jpeg':{'p':.3,'quality':[40,101]}},{'jpeg':{'p':.3,'quality':[90,40]}},
             {'jpeg':{'p':.3,'quality':[40.5,90]}},{'jpeg':{'p':2}},{'flare':{'p':.1}},{'gamma':{'p':.1}}]
        for change in bad:
            c=dict(copy.deepcopy(good),**change)
            with self.assertRaises(ValueError,msg=change):aug.photometric_config(c)
            with self.assertRaises(ValueError,msg=change):aug.SampleAugment({'profile':'v1','photometric':c},1,0,0,'unused','task')
        with self.assertRaises(ValueError):aug.photometric_config(['jpeg'])
        for empty in (None,{},{op:{'p':0} for op in OPS}):self.assertIsNone(aug.photometric_config(empty))
        self.assertIsNotNone(aug.photometric_config({'jpeg':{'p':.3}}))
        self.assertEqual(aug.SampleAugment({'profile':'v1','photometric':{}},1,0,0,'unused','task').degradation,{})



# ----------------------------- V4b global texture (NOT FOR SUBMISSION) -----------------------------
class V4bGlobalTexture(V4Case):
    def same_decisions(self,a,b,sa,sb,msg):
        self.assertEqual((sa,a.idle_arm,a.geom,a.color,a.noise_seed,a.distractor_on,sorted(a.textures),a.degradation),
                         (sb,b.idle_arm,b.geom,b.color,b.noise_seed,b.distractor_on,sorted(b.textures),b.degradation),msg)
        self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state,msg)
        self.assertEqual(a.occlusion_focus(),b.occlusion_focus(),msg)
        for c in CAMS:
            x,y=a.occlusion_blocks(c,120,160,a.occlusion_focus()),b.occlusion_blocks(c,120,160,b.occlusion_focus())
            self.assertTrue([f for _,*f in x]==[f for _,*f in y] and all(np.array_equal(u[0],v[0]) for u,v in zip(x,y)),msg)

    def test_v4b_bitwise_before_global_mode(self):
        import subprocess
        try:old=git_module(V4_PHOTOMETRIC,'aug_v4_photometric',self.root)
        except (OSError,subprocess.CalledProcessError) as e:self.fail(f'pre-V4b augment.py required for bitwise regression: {e}')
        v2=config('v2');v2.update(color={'p':.5},geometric={'p':.5},texture={'p':.5,'source':'procedural'},distractor={'p':.5,'library_dir':str(self.root),'max_count':2})
        for name,cfg,n in (('v1',config('v1'),12),('v1-defaults',{'profile':'v1'},12),('v2',v2,12),('v2b-overlay',self.v2b_overlay,12),
                           ('finetune_v2b',self.v2b,18),('finetune_v4_occlusion',self.v4,18)):
            for i in range(n):
                kind=('left','right','none')[i%3];prefixed=i%2==1
                a,sa,oa=self.run_pair(old,cfg,i,kind,prefixed);b,sb,ob=self.run_pair(aug,cfg,i,kind,prefixed)
                self.assertEqual((sa,a.idle_arm,a.geom,a.color,a.distractor_on,sorted(a.textures)),(sb,b.idle_arm,b.geom,b.color,b.distractor_on,sorted(b.textures)),(name,i))
                for k in a.textures:self.assertTrue(np.array_equal(a.textures[k],b.textures[k]))
                for x,y in zip(oa,ob):
                    self.assertEqual(set(x),set(y))
                    for k in x:self.assertTrue(torch.equal(x[k],y[k]),(name,i,k))
                self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)
                self.assertFalse(b.global_texture)

    def test_v4b_global_whole_frame_temporal_teacher_policy_eval(self):
        from unittest.mock import patch
        from lingbotvla.data.vla_data import utils
        only=dict(copy.deepcopy(self.v4b),color={'p':0},geometric={'p':0},photometric={});only['texture']['p']=1;only['occlusion']['p']=0
        for i in range(9):
            obj,_,(s,t,fs,ft)=self.run_pair(aug,only,i,('left','right','none')[i%3])
            self.assertTrue(obj.global_texture and not obj.textures)
            for c in CAMS:
                tile,alpha=obj.global_texture_params(c);self.assertTrue(.1<=alpha<=.3 and tile.shape==(256,256,3))
                for frame,student,teacher in ((self.frames(0),s,t),(self.frames(4),fs,ft)):
                    im=aug.uint8_hwc(frame[c])
                    self.assertTrue(torch.equal(student[c],aug.tensor_image(aug.overlay_texture(im,{'table':tile},(None,0.,alpha,0.)),frame[c])),(i,c))
                    self.assertTrue(torch.equal(teacher[c],frame[c]))                                       # teacher untouched
        plain=dict(copy.deepcopy(only),profile='v2',distractor={'p':0})                               # no v2b distractor placement
        obj=aug.SampleAugment(plain,42,3,1,'unused','task');s=obj.apply_pair(self.frames(0))[0];tile,alpha=obj.global_texture_params('camera_top')
        self.assertTrue(np.array_equal(aug.uint8_hwc(s['camera_top']),aug.overlay_texture(aug.uint8_hwc(self.frames(0)['camera_top']),{'table':tile},(None,0.,alpha,0.))))
        noise=np.random.default_rng(3).integers(0,256,(256,256,3)).astype(np.uint8)
        calls=[]
        def fake(tc,rng):
            calls.append(1);out=noise.copy()
            if len(calls)%2==0:out=255-out                                                          # any second texture would differ
            return out
        with patch.object(aug,'make_texture',side_effect=fake):
            obj,_,(s,_,fs,_)=self.run_pair(aug,only,5,'none')
            self.assertEqual(len(calls),len(CAMS))                                                     # one texture per camera, shared by both frames
            for k,c in enumerate(CAMS):
                im=aug.uint8_hwc(self.frames(0)[c]);out=aug.uint8_hwc(s[c]);tile=noise if k%2==0 else 255-noise
                alpha=float(aug.sample_rng(42,3,5,f'global_texture:{c}').uniform(.1,.3))
                expected=aug.overlay_texture(im,{'table':tile},(None,0.,alpha,0.))
                self.assertTrue(np.array_equal(out[:60],expected[:60]) and np.array_equal(out[60:],expected[60:]))   # same texture above and below
                changed=(out.astype(int)-im).any(-1)
                self.assertGreater(changed.mean(),.9);self.assertGreater(changed[75:96,90:120].mean(),.9)  # objects included
        full=dict(copy.deepcopy(self.v4b),color={**self.v4b['color'],'p':1},geometric={**self.v4b['geometric'],'p':1},
                  photometric={op:dict(self.v4b['photometric'][op],p=1) for op in OPS})
        full['texture']['p']=1;full['occlusion']['p']=1
        for i in range(6):
            obj,_,(s,t,fs,ft)=self.run_pair(aug,full,i,('left','right','none')[i%3]);focus=obj.occlusion_focus()
            for c in CAMS:
                tile,alpha=obj.global_texture_params(c)
                for frame,student,teacher in ((self.frames(0),s,t),(self.frames(4),fs,ft)):
                    im=aug.uint8_hwc(frame[c]);geom=aug.geometry(aug.overlay_texture(im,{'table':tile},(None,0.,alpha,0.)),obj.geom)
                    # texture -> geometry -> colour -> photometric -> Cutout
                    expected=aug.occlude(aug.degrade(aug.color_image(geom,obj.color,obj.noise_seed),obj.degradation),obj.occlusion_blocks(c,120,160,focus))
                    self.assertTrue(torch.equal(student[c],aug.tensor_image(expected,frame[c])),(i,c))
                    self.assertTrue(torch.equal(teacher[c],aug.tensor_image(aug.geometry(im,obj.geom),frame[c])))
            same=self.frames(0)
            s,_,fs,_=aug.SampleAugment(copy.deepcopy(full),42,3,i,'unused','task').apply_pair(same,{k:v.clone() for k,v in same.items()})
            self.assertTrue(all(torch.equal(s[c],fs[c]) for c in CAMS))
            prefixed=aug.SampleAugment(copy.deepcopy(full),42,3,i,'unused','task').apply_pair({f'observation.images.{k}':v for k,v in same.items()})[0]
            self.assertTrue(all(torch.equal(s[c],prefixed[f'observation.images.{c}']) for c in CAMS))   # applied once
        item={'action.arm':torch.full((2,2),2.),'observation.state.arm':torch.ones(2),'action.arm_is_pad':torch.zeros(2),'task':'original'}
        def context():
            c=aug.SampleAugment(copy.deepcopy(only),42,1,2,'unused','task');c.seen=['original'];return c
        with patch.object(utils,'compute_image_token_count',return_value=10), patch.object(utils,'prepare_language',side_effect=lambda model,tokenizer,b:(b['prompt'],None)):
            baseline=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True)
            evaluated=feature_harness(utils).apply(copy.deepcopy(item),policy_eval=True,aug_context=context())
            for key in ('images','pil_images','state'):self.assertTrue(torch.equal(baseline[key],evaluated[key]),key)
            clean=feature_harness(utils).apply(copy.deepcopy(item))
            trained=feature_harness(utils).apply(copy.deepcopy(item),aug_context=context())
        for key in ('actions','state','pil_images'):self.assertTrue(torch.equal(clean[key],trained[key]),key)
        self.assertEqual((evaluated['lang_tokens'],trained['lang_tokens']),('original','original'))
        self.assertFalse(torch.equal(clean['images'],trained['images']))

    def test_v4b_ack_required_and_no_texture_dirs(self):
        from unittest.mock import patch
        tex=self.v4b['texture']
        for change in ({'global_ack':None},{'global_ack':'yes'},{'global_ack':'pending_organizer_confirmation'},{'p':None,'global_ack':None},
                       {'source':'robotwin_seen','seen_dir':'/x/seen'},{'source':aug.ORACLE_SOURCE},{'alpha':[.1,1.5]},{'alpha':[.3,.1]},{'alpha':.2}):
            t={k:v for k,v in dict(tex,**change).items() if v is not None}
            with self.assertRaises(ValueError,msg=change):aug.SampleAugment(dict(self.v4b,texture=t),42,0,0,'unused','task')
        for ok in ({'p':0,'global_ack':None},{'p':.3},{'source':'procedural'}):
            aug.SampleAugment(dict(self.v4b,texture={k:v for k,v in dict(tex,**ok).items() if v is not None}),42,0,0,'unused','task')
        aug.SampleAugment(copy.deepcopy(self.v4),42,0,0,'unused','task')                                 # V4 (overlay, p 0) needs no ack
        boom=AssertionError('procedural_v2 must not read texture folders or images')
        kinds,legacy=[],aug.procedural_texture
        wrapped=tuple((lambda f,k:(lambda rng,size=256:(kinds.append(k),f(rng,size))[1]))(f,8+k) for k,f in enumerate(aug.PROCEDURAL_V2))
        def old(rng,size=256,kind=None):
            kinds.append(kind);return legacy(rng,size,kind)
        forced=copy.deepcopy(self.v4b);forced['texture']['p']=1
        with patch.object(aug,'texture_files',side_effect=boom),patch.object(aug,'oracle_unseen_files',side_effect=boom),\
             patch.object(aug,'read_texture',side_effect=boom),patch.object(aug,'read_oracle_texture',side_effect=boom),\
             patch.object(aug.Image,'open',side_effect=boom),patch.object(aug,'PROCEDURAL_V2',wrapped),patch.object(aug,'procedural_texture',side_effect=old):
            for i in range(12):self.run_pair(aug,forced,i,'none')
            textures=[aug.make_texture({'source':'procedural_v2'},aug.sample_rng(9,0,i,'families')) for i in range(300)]
        self.assertEqual(set(kinds),set(range(15)))                                                       # 8 legacy + 7 new families
        self.assertTrue(all(t.shape==(256,256,3) and t.dtype==np.uint8 for t in textures))
        for k,f in enumerate(aug.PROCEDURAL_V2):
            a,b=f(aug.sample_rng(1,0,k,'f')),f(aug.sample_rng(1,0,k,'f'))
            self.assertTrue(np.array_equal(a,b) and a.shape==(256,256,3) and a.dtype==np.uint8,f.__name__)
            self.assertFalse(np.array_equal(a,f(aug.sample_rng(1,0,k+100,'f'))),f.__name__)
        with self.assertRaises(ValueError):aug.safe_path('/tmp/assets/unseen/image.png')                 # unseen guard unchanged

    def test_v4b_matches_v4_except_texture(self):
        forced=copy.deepcopy(self.v4b);forced['texture']['p']=1
        fired=0
        for i in range(36):
            kind=('left','right','none')[i%3]
            a,sa,oa=self.run_pair(aug,self.v4,i,kind)
            for cfg in (self.v4b,forced):
                b,sb,ob=self.run_pair(aug,cfg,i,kind)
                self.same_decisions(a,b,sa,sb,i)
                for c in CAMS:self.assertTrue(torch.equal(oa[1][c],ob[1][c]) and torch.equal(oa[3][c],ob[3][c]))   # teachers
                students_equal=all(torch.equal(oa[k][c],ob[k][c]) for k in (0,2) for c in CAMS)
                self.assertEqual(students_equal,not b.global_texture,(i,cfg is forced))
                if cfg is self.v4b:fired+=b.global_texture
                else:self.assertTrue(b.global_texture)
        self.assertTrue(4<=fired<=20,fired)                                                                # p = 0.3 over 36 samples

    def test_v4b_profile_differs_only_in_texture(self):
        import yaml
        from string import Template
        def flat(d,prefix=''):
            out={}
            for k,v in d.items():out.update(flat(v,f'{prefix}{k}.') if isinstance(v,dict) else {f'{prefix}{k}':v})
            return out
        v4,v4b=flat(profile('finetune_v4_occlusion')),flat(profile('finetune_v4b_global_texture'))
        diff={k for k in v4.keys()|v4b.keys() if v4.get(k,KeyError)!=v4b.get(k,KeyError)}
        self.assertTrue(diff and all(k.startswith('data.aug.texture.') for k in diff),diff)
        self.assertEqual(profile('finetune_v4b_global_texture')['data']['aug']['texture'],
                         {'p':.3,'mode':'global','source':'procedural_v2','alpha':[.1,.3],'global_ack':'PENDING_ORGANIZER_CONFIRMATION'})
        self.assertEqual(v4['data.aug.texture.p'],0)
        marker=(REPO/'Training/configs/finetune_v4b_global_texture.NOT_FOR_SUBMISSION').read_text()
        self.assertTrue('§2.1.2' in marker and 'must not be submitted' in marker and '不得提交' in marker)
        self.assertNotIn('DISTRACTOR_LIBRARY',(REPO/'Training/configs/finetune_v4b_global_texture.yaml').read_text())
        env={k:'/x' for k in ('MODEL_PATH','TOKENIZER_PATH','MOGE_PATH','RESUME_CHECKPOINT','REPO_ROOT','RUN_DIR')}
        Template(yaml.safe_dump(profile('finetune_v4b_global_texture'))).substitute(env)
        prepare=(REPO/'Training/prepare.py').read_text()
        self.assertIn("'finetune_v4b_global_texture'",prepare);self.assertIn('finetune_v4b_global_texture.NOT_FOR_SUBMISSION',prepare)
        aug.SampleAugment(copy.deepcopy(self.v4b),42,0,0,'unused','task')


if __name__=='__main__':unittest.main(verbosity=2)
