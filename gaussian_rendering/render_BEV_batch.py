import subprocess
import random
import numpy as np

random.seed(42)

# List of model paths to process
list_input_A_20 = ["cf73b1d0-f", "d1975493-c", "6a8012f7-6", "dd52a9f5-b", "e884ec01-f", "1130c5c3-d", "4ad7f5f4-e", "8fcb9d20-7", "9fe3c4c8-e", # ScanNet 0000_00 à 0003  sans sans rot avec 20% overlap
                "907ce60c-e", "b7d6f45f-0", "0eb32dda-d", "f07b55cc-b", "e621aeeb-6", "b3ac7163-4", "9dd629cb-0", "65361037-d", "b5c8de71-a", "5542d62f-5", # ScanNet 0004 à 0009  sans sans rot avec 20% overlap
                "7f2392e6-b", "c40ef901-d", "95c3bec0-3", "28525205-8", #"041f63bb-4", # model 12 not exctracted correctly
                "0a0d612e-a", "7806d8a7-0", "43c67959-d", "faf11e44-d",   # ScanNet 0010 à 0013
                "0d53fae9-2", "1f78ca3d-c", "c3ba28f0-2", "0c6ea7f6-0", "a77e6745-3", "de88e818-4", "67e21fcf-5", "e5f0cec9-9",      # ScanNet 0014 à 0018
                "52e6c1c6-6", "7c47fc37-a", 
                "449e288a-c", "d8db51d7-3", #"54e00d8a-4", 
                "cc071736-3", "ce349578-a", "5686541f-6",   # ScanNet 0019 à 0022
                "c8af537e-1", "ab30c99e-f", "27b3ccc4-0", "456bcb01-7", "82c1989c-7", "8d43d189-3", "5eec7d8b-b"    # ScanNet 0023 à 0025
                ]                                                                                                                           
list_input_B_20 = ["ca8e8584-8", "b67d3578-7", "de745fcd-c", "df5ef157-8", "66c192f1-4", "354e2429-9", "2bf12fcd-2", "d4ffd475-3", "488abdae-b", # ScanNet 0000_00 à 0003  sans sans rot avec 20% overlap
                "24a018b3-4", "5d4a7812-d", "ea378b1f-c", "ad1d5b24-a", "e3523d2f-e", "7f5ef545-8", "64f450cb-c", "3b077b1b-9", "d769a557-a", "873ab718-f", # ScanNet 0004 à 0009  sans sans rot avec 20% overlap
                "bc9e5dd7-d", "0fc84b9a-c", "1a78c370-0", "ec5795f2-2", #"6fee1aab-7",
                "48113a2e-1", "530e4067-c", "ce536b38-f", "78bbd074-c",    # ScanNet 0010 à 0013
                "11a3acc9-8", "6fea5eb9-a", "29018d9c-8", "764b4dd6-3", "68e7a7b9-e", "ddc91e7b-4", "7a729540-a", "e7bb2d92-2",         # ScanNet 0014 à 0018
                "45b76476-e", "1407af2a-8", 
                "8f2770fd-0", "6ee881b1-0", #"e7de4e2c-2", 
                "198fa7ce-9", "67bdcda0-7", "79bb9ba2-3",  # ScanNet 0019 à 0022
                "bd0b2d0a-e", "de70258f-9", "077d3799-4", "5d347d82-3", "3fc7280e-6", "1ba7ea36-1", "09597743-d"   # ScanNet 0023 à 0025
                ] 
list_input_A_40 =  ["3f6f971c-5", "7389d01d-1", "ed17418d-b", "edc49361-a", "82e0b8cc-6", "c7d2771a-2", "84f9dc11-e", "25243b29-2", "817a32ab-0", "9e4fadf0-f", "84890913-a", "8a3cc116-3", "e242672e-9", "1abb3f45-8", "d4cfb5ca-7", "ae548e81-b", "671d4652-6", "4c9d8d31-3", "174c5e73-4", "5abdbf2d-d", "afbdfb23-4", "475b79ba-8", "488cc95f-4", "fc2f51e7-c", "12b32921-d", "32b403b5-7", "dc32099f-e", "c6fec681-1", "63b0796c-9", "4a07f33a-0", "7513c5d3-6", "32ff8d87-8", "9338129e-6", "552fdbef-2", "8241b5dd-4", "e6a07d2d-2", "79fd611f-1", # "afa603d3-0", 
                    "8cf6266d-2", "6a52a6d6-5", "29df5e02-0", "adcc687e-5", "cfbc8e53-c", "bdd1c267-f", "8dde3bab-3", "4ec4669b-c", "136f0ee8-0", "16d3fcdc-6", "9f406afe-b", "e554ec0a-2", "86b2932e-7"]
list_input_B_40 =  ["54558e89-2", "eb55d98c-b", "ef9bd2f2-6", "f9ed562c-d", "ae39b77e-2", "210a5d6e-c", "8230ab88-6", "753eece5-5", "61687c14-2", "c4bd7bcb-c", "e2040419-0", "6a0109b4-5", "949ca84d-9", "150a0c41-0", "ee69ceb3-8", "5df0f2de-0", "0510b747-7", "a22a7ff1-a", "ab4354fb-7", "2c57389c-d", "d93ae879-5", "f293dbd1-c", "667e1bf3-a", "91da8d82-0", "141b86da-a", "793574f9-4", "ffcaaae7-e", "4d27643c-7", "6e199274-c", "14bd86d2-6", "f91a4bf2-4", "794c575a-a", "2e3d5787-b", "a76fc1f8-c", "ec189529-d", "47e4fe3d-7", "5ae4d89c-b", # "ebb98de2-4", 
                    "71f0c0bc-e", "00a83c40-c", "3a3918ee-2", "e3083bb8-5", "350f1a77-f", "41a5adae-1", "81ba34df-4", "1127db0e-c", "aaf02914-1", "9a656054-1", "8647aeac-7", "e0f08eb8-1", "e8180f23-3"]

list_input_A_60 =  ["0a7b84cc-2", "8911c0b1-7", "53285177-1", "6b9e90b3-7", "bfbd8e4c-d", "8a65478d-3", "4b3b3915-6", "dee99987-2", "9aa68ac2-0", "a75b7894-0", "ae2e9bad-4", "1211530c-5", "796b435f-c", "3bd19d37-1", "509aaca0-3", "6137c3ae-2", "83316952-7", "e44bd5ee-0", "2b963850-8", "47f32b97-2", "03ffe7c5-9", "2ed94608-1", "c5621f76-a", "50039bbd-0", "7945c9ad-d", "5fc0d514-5", "bae2e2af-c", "6fbc72eb-b", "c1ba6a3d-4", "915a3d49-c", "69f37403-a", "0f7ee769-c", "c6cbdc64-b", "aef83f39-1", "9bc8755c-d", "25b2438e-e", "dd7e8cd4-4", # "06ed2b6a-1", 
                    "90d070e3-e", "c8eb8ef6-f", "6ac13b93-7", "d4c3fe34-4", "b796124f-0", "c214eeb2-7", "10450511-3", "7174449e-b", "03cf81f5-7", "8293bca1-6", "a735f68f-8", "8e963913-9", "c3f74cd0-2"]
list_input_B_60 =  ["15954822-3", "69584a9b-6", "ddc9e3b5-e", "e9bb34a6-2", "f136b99b-d", "73dbe85c-9", "d8a65c43-4", "3f009a84-b", "77d53965-3", "c3606ae6-b", "f1c98f28-a", "25f64e49-6", "88dbe0a1-4", "976d0651-3", "c91e0da5-e", "f6841835-3", "3163cc58-3", "44abc45c-1", "3af2851f-1", "63987d6f-0", "e91687e9-2", "5d7db77d-1", "1768b0ac-e", "3e266abf-6", "fc7c46f1-f", "570a68e2-c", "7dab8780-6", "aa70ec99-3", "6f508d04-c", "9af16c91-4", "9ae144ac-8", "85945467-8", "0c504447-d", "9b92b397-9", "9dc072b9-c", "dc106513-0", "b977273f-c", # "e4a85015-f", 
                    "fe6633ee-9", "10934d07-0", "498cf879-f", "505d7805-a", "f1eb6079-5", "989b9fa5-3", "2e3a9525-5", "4454a904-f", "f6ce1e16-4", "774e824b-1", "9bae67a6-8", "0c30b897-8", "c5877a5c-5"]
list_input_A_80 = ["37979e3b-6", "03691fe8-2", "80a71dd6-2", "b46ad1d5-0", "67b6ad6c-b", "b8f41a0f-b", "3c713642-0", "4602c2c7-c", "b747861b-2", "20189fda-8", "8a887d85-c", "b2f50495-d", "629a33b5-5", "f606c869-d", "563f592f-8", "fc9b9607-5", "987b4c89-e", "308bff3d-3", "a727768a-0", "0adaff74-0", "4e724733-1", "4ddfa48e-b", "e1435a32-7", "8d17c5f1-c", "e14b8a96-c", "d0b41675-e", "a3a76b1a-f", "bff85797-7", "9225fb22-3", "baacb0e3-9", "10759c3f-5", "d56e5e7d-f", "b38fa393-6", "127dd272-9", "419a3def-6", "890224e1-4", "b314ee6a-a", #"ec7bd912-a", 
                    "4039c49c-f", "a4049048-d", "c1bad3b7-f", "bf4ba9af-f", "686a3e99-1", "b30c187a-4", "db3f77f7-d", "0eb5107f-3", "126d89b9-3", "dc730901-b", "e2ee8023-8", "53c0afe2-4", "e8319758-9"]
list_input_B_80 = ["d5d76643-e", "9388a63e-e", "ce73afec-7", "157c9243-8", "9b1d7551-3", "b1f69bf2-8", "e3e3a6b7-5", "8b51840e-0", "13932a02-5", "f1aecafb-8", "92a0056a-3", "2fc0b666-f", "790030f2-1", "53bb1528-6", "ca3c44fd-3", "4fc16631-8", "0475ad34-c", "813f5591-4", "c606b1d7-f", "22dc88e2-e", "ffc2b437-5", "56c0b2d8-8", "b22581c4-d", "d1dc798f-3", "69d483b5-7", "f09fc51c-8", "da5ee4b4-5", "f3b1a632-b", "10d81bb2-1", "7e892bae-f", "0b46bd95-b", "05031f2b-2", "803edf5d-b", "ecdf12d1-6", "4f37b358-d", "188161b8-2", "f055301f-2", #"f6502850-7",
                    "6ed83fc6-f", "f291aa42-7", "d7339468-e", "126cdc77-2", "3d3a18a4-b", "a034be17-d", "c2c7c8f4-f", "d5837010-2", "0933e70b-3", "1b3a9695-6", "8d71d144-6", "a8f04706-1", "833cfd00-3"]

# NOTE - lists for TUM RGBD Dataset
# list_input_A_20 = ["b116c559-6", "cebda6ca-a", "11659421-7", "e756138a-8", "7239c878-6", "4e3231d8-4"]
# list_input_B_20 = ["08548c83-3", "d84cea1d-c", "9f15e58d-a", "1893ee3f-7", "25daa5b5-6", "67358de2-7"]

# list_input_A_40 = ["11461e94-e", "dd014021-3", "a31d50f8-d", "4f03e571-7", "3d556893-6", "b6d85aec-b"]
# list_input_B_40 = ["2e1f4d1f-3", "94f7dbc9-4", "a2b29156-2", "89848938-9", "a5e466a8-d", "40d389c8-2"]

# list_input_A_60 = ["ba85dfce-9", "08040aff-9", "62e44626-0", "a9c3f306-5", "0890792f-4", "5b71c76a-c"]
# list_input_B_60 = ["6d276e58-f", "1c8cf120-5", "4efc3757-1", "3a9aa002-b", "9a72adc5-d", "04f13725-e"]

# list_input_A_80 = ["ce27471a-e", "556d59e8-8", "128f7666-1", "c4856a27-f", "edc69b91-e", "6e6946de-5"]
# list_input_B_80 = ["2e7b4a38-c", "c65ef6bf-7", "56e066e7-c", "3c684cf4-c", "9bb5361a-9", "dd148c71-5"]

# list_input_1 = [ "1a9ac767-e", "1f9b14d3-d", "5d32a1f3-b", "d3704cc7-0", "f93c7e6b-3", "7f50ef3c-9", "0969bbfb-1", "54557daf-2", "2ec64865-d", "763fc969-1", "693dee5c-2", "2b26e56b-0", "e6906b12-c",] #Overlap test on tum
# list_input_2 = [ "8dac0a55-c", "4b21c750-d", "b179c753-3", "5a628a5a-6", "9d978f30-1", "4a57ddd6-e", "59307d31-2", "c83230cf-6", "9bcab74a-1", "8c81b7b3-b", "51a095ce-4", "ba5c428e-e", "c64b9a58-8",]

# list_input_1 = ["8911c0b1-7", "3ca685dd-1", "0dc7e723-0", "052a9295-a"]
# list_input_2 = ["69584a9b-6", "7704faae-9", "19bdf0c1-7", "bdcac7cc-e"] # test on pcd init number

# list_input_1 = ["4e3231d8-4"]
# list_input_2 = ["67358de2-7"] # test multi-resolution
def load_rot_list(path_list):
    """
    Loads the rotation list from the already saved matrix.
    We're doing this because we didn't thought about saving the depth images with the rgb ones at 
    the beginning and we can do this to prevent ourself from re-redering everything.
    
    Args:
        path (str): Path to the file containing the rotation list.
        
    Returns:
        list: List of rotations.
    """
    list_rot = []
    for path in path_list :
        path = path + "/renders_V2/camera_center_pose_and_rot_no_noise.npy"
        rot = np.load(path)[2]
        # print("rotation : ", rot)
        list_rot.append(int(rot))
    return list_rot


list_input_A = ["/media/hleblond/DATA/DATASETS_DATA/ScanNet/output/"+path for path in list_input_A_20+list_input_A_40+list_input_A_60+list_input_A_80]
list_input_B = ["/media/hleblond/DATA/DATASETS_DATA/ScanNet/output/"+path for path in list_input_B_20+list_input_B_40+list_input_B_60+list_input_B_80]
# list_input_A = ["/home/hleblond/Bureau/PhD/Depth_3DGS/output/8911c0b1-7"]
# list_input_B = ["/home/hleblond/Bureau/PhD/Depth_3DGS/output/69584a9b-6"]
list_input_A = list_input_A
list_input_B = list_input_B
list_rot = load_rot_list(list_input_B)
noise = False
list_noise_degree = [random.uniform(0, 1) for _ in range(len(list_input_A))]

# model_paths = ["output/37979e3b-6", "output/f17bb754-7", "output/9b1d7551-3"]

for ind, path in enumerate(list_input_B):
    
    command_A = ["python3", "gaussian_rendering/render_BEV.py", "-m", list_input_A[ind], "--rotation", str(0), "--add_noise", str(noise), "--noise_amount_degree", str(list_noise_degree[ind])]
    command_B = ["python3", "gaussian_rendering/render_BEV.py", "-m", path, "--rotation", str(list_rot[ind]), "--add_noise", str(noise), "--noise_amount_degree", str(list_noise_degree[ind])]  # Pass only one path at a time
    try:
        subprocess.run(command_A, check=True)
        subprocess.run(command_B, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error processing {path}: {e}")