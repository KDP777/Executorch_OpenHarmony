该路径下executorch文件夹为空，请到官网下载源码到executorch文件夹后，再进行编译;

>cd executorch
>
>#源码获取
>
>git clone -b release/0.7 https://github.com/pytorch/executorch.git
>
>#获取executorch的submodule,在executorch主目录下输入:
>
>./install_executorch.sh --clean
>
>git submodule sync
>
>git submodule update --init --recursive