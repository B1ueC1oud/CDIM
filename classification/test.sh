

##CIFAR10-C
#CUDA_VISIBLE_DEVICES=0 python multi_test_time.py --cfg cfgs/cifar10_c/ours_multi.yaml SETTING reset_each_shift  LOSS.DESC "OTTA_cifa10_CDIM"

##CIFAR100-C
CUDA_VISIBLE_DEVICES=6 python multi_test_time.py --cfg cfgs/cifar100_c/ours_multi.yaml SETTING reset_each_shift  LOSS.DESC "OTTA_cifa100_CDIM"

##IMAGENET-C
#CUDA_VISIBLE_DEVICES=2 python multi_test_time.py --cfg cfgs/imagenet_c/ours_multi.yaml SETTING reset_each_shift LOSS.DESC "OTTA_iamgenet_CDIM"