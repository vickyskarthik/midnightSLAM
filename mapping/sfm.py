import pycolmap, sys, pathlib
root=pathlib.Path(sys.argv[1]); db=root/'db.db'; img=root/'images'; out=root/'sparse'; out.mkdir(exist_ok=True)
if db.exists(): db.unlink()
eo=pycolmap.FeatureExtractionOptions(); eo.sift.max_num_features=4000
ro=pycolmap.ImageReaderOptions(); ro.camera_model='SIMPLE_RADIAL'; ro.camera_params='1000,360,640,0'
pycolmap.extract_features(db,img,camera_mode=pycolmap.CameraMode.SINGLE,reader_options=ro,extraction_options=eo)
so=pycolmap.SequentialPairingOptions(); so.overlap=12; so.quadratic_overlap=True
pycolmap.match_sequential(db,pairing_options=so)
mo=pycolmap.IncrementalPipelineOptions(); mo.ba_refine_focal_length=True; mo.ba_refine_extra_params=True
recs=pycolmap.incremental_mapping(db,img,out,options=mo)
for k,r in recs.items(): print(k, r.summary())
