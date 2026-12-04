import os
import glob
import shutil
import ants

def register_to_fixed(fixed_path, moving_path, output_image_path, output_mat_path=None, transform_type='SyN'):
    print(f'Reading fixed image: {fixed_path}')
    fixed = ants.image_read(fixed_path)

    print(f'Reading moving image: {moving_path}')
    moving = ants.image_read(moving_path)

    print(f'Registering moving → fixed using {transform_type} ...')
    mytx = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform=transform_type
    )
    print('Registration Done.')

    # saving the registered image
    ants.image_write(mytx['warpedmovout'], output_image_path)
    print(f'Warped image saved to: {output_image_path}')

    if output_mat_path is not None:
        affine_transform = mytx['fwdtransforms'][-1]
        shutil.copyfile(affine_transform, output_mat_path)
        print(f'Affine matrix saved to: {output_mat_path}')

    return mytx

if __name__ == "__main__":
    input_path = "/data/nnUNet_raw/Dataset402_AISD/imagesTs"
    atlas_path = "./atlas/skullstripped/CTBrain_skullstripped.nii.gz"

    nii_files = glob.glob(os.path.join(input_path, "*.nii.gz"))
    for idx, file_path in enumerate(nii_files):
        print(f"\n[{idx+1}/{len(nii_files)}] Processing: {file_path}")
        register_to_fixed(
            fixed_path=file_path,
            moving_path=atlas_path,
            output_image_path=file_path.replace("_0000.nii.gz", "_0001.nii.gz"),
            output_mat_path=None,
            transform_type='SyN'
        )