 ### 简介 
本文档构建atlas300-3.2.0.alpha001合设容器镜像，具有可扩展性。   
这里制作好了现成的，大家按照帖子里的方法安装了docker后，拉下来就可以用了。   
 **docker pull swr.cn-north-4.myhuaweicloud.com/ascend-develop/atlas300-catenation:3.2.0.alpha001**     

使用命令进入容器    
  **docker run -it -e ASCEND_VISIBLE_DEVICES=0 -v \\${install_path}/driver:${install_path}/driver -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi swr.cn-north-4.myhuaweicloud.com/ascend-develop/atlas300-catenation:3.2.0.alpha001**    

其中${install_path}为驱动安装路径（执行上面启动命令需要完成下方的前提条件）。    

详细操作步骤如下：
 ### 前提条件： 
1.容器场景，需用户自行安装docker（版本要求大于等于18.03）。   
- 切换到root用户，更新源并安装docker，这里使用docker.io即可    
su - root   
apt-get update   
apt-get install docker.io   
- 创建docker用户组，应用用户加入docker组    
（1）创建docker用户组     
    sudo groupadd docker     
（2）应用用户加入docker用户组     
   sudo usermod -aG docker ${USER}     
（3）重启docker服务    
   sudo systemctl restart docker     
（4）切换或者退出当前账户再从新登入

  su root             切换到root用户    
  su ${USER}          再切换到原来的应用用户以上配置才生效    

2.容器OS镜像可从Docker Hub拉取。     
3.宿主机已安装驱动和固件，详情请参见[《CANN 软件安装指南 (开发&运行场景, 通过命令行方式)》](https://support.huaweicloud.com/instg-cli-cann202/atlasrun_03_0002.html)的“准备硬件环境”章节。    
4.宿主机已安装实用工具包toolbox，详情请参见[《CANN 软件安装指南 (开发&运行场景, 通过命令行方式)》](https://support.huaweicloud.com/instg-cli-cann202/atlasrun_03_0002.html)的“安装运行环境（推理）>在容器安装>在宿主机安装实用工具包”章节。    
5.如需配置网络代理，请参见[配置系统网络代理](https://support.huaweicloud.com/instg-container-image202/atlasdo_03_0022.html)。    

 ### 操作步骤   
1.以root用户登录服务器。

2.将toolbox软件包提供的Dockerfile文件所在目录拷贝到服务器任意路径下（以“/home/HwHiAiUser/”为例）。    
cp -r /usr/local/Ascend/toolbox/latest/Ascend-Docker-Images /home/HwHiAiUser/

3.构建镜像ascendbase-infer。    
 a.进入Dockerfile所在路径。   
   cd /home/HwHiAiUser/Ascend-Docker-Images/ascendbase-infer/ubuntu18.04-x64   
 b.请在当前目录准备以下文件。    
   - 1.Python-3.7.5.tgz
   获取方式：wget https://www.python.org/ftp/python/3.7.5/Python-3.7.5.tgz   
   - 2.sources.list
   获取方式：cp /etc/apt/sources.list ./ 并且将sources.list中的https改为http(可以使用给出的)    
   - 3.Ascend-cann-toolkit_20.2.alpha001_linux-x86_64.run  
   [获取方式](https://ascend.huawei.com/zh/#/software/cann/community)：历史版本中的3.2.0.alpha001，将开发套件包上传到当前目录      
   - 4.Ascend-cann-nnrt_20.2.alpha001_linux-x86_64.run
   [获取方式](https://ascend.huawei.com/zh/#/software/cann/community)：历史版本中的3.2.0.alpha001，将nnrt包上传到当前目录      
   - 5.当前目录自带的Dockerfile修改为我们给出的Dockerfile。   
 
 c.在当前目录执行以下命令构建镜像ascendbase-infer。
   docker build -t ascendbase-infer:base_TAG .
   ![输入图片说明](https://images.gitee.com/uploads/images/2021/0317/165039_1934bfac_7985487.png "屏幕截图.png")     
   注意不要遗漏命令结尾的“.”

   当出现“Successfully built xxx”表示镜像构建成功。   
  构建完成后，执行以下命令查看镜像信息
   docker images
   ![输入图片说明](https://images.gitee.com/uploads/images/2021/0318/141352_5c177522_7985487.png "屏幕截图.png")    
  到此，基础的300合设镜像已经制作完成。   

 ### 安装第三方库
上述的镜像只包含了开发套件包和nnrt包，要跑通样例还需准备各种第三方库。   
1.基于镜像ascendbase-infer：20210318-ubuntu18.04-x64打包并进入容器：
docker run -it f259a137e3e0 /bin/bash  
![输入图片说明](https://images.gitee.com/uploads/images/2021/0318/144632_1e076603_7985487.png "屏幕截图.png")    
进入容器后我们就需要开始安装第三方库
   - 1.[opencv_cplusplus](https://gitee.com/ascend/samples/blob/master/cplusplus/environment/opencv_install/README_300_CN.md)   
   - 2.[presenteragent_install](https://gitee.com/ascend/samples/blob/master/cplusplus/environment/presenteragent_install/README_300_CN.md)   
   - 3.[atlasutil_install](https://gitee.com/ascend/samples/blob/master/cplusplus/environment/atlasutil_install/README_300_CN.md)   
   - 4.opencv_python    
      1.  安装pip3  
    **sudo apt-get install python3-pip**      
      2.  安装pillow 的依赖    
    **sudo apt-get install libtiff5-dev libjpeg8-dev zlib1g-dev libfreetype6-dev liblcms2-dev libwebp-dev tcl8.6-dev tk8.6-dev python-tk**

      3.  安装python库  
     **python3.6 -m pip install --upgrade pip --user -i https://mirrors.huaweicloud.com/repository/pypi/simple**   
     **python3.6 -m pip install Cython numpy pillow tornado==5.1.0 protobuf --user -i https://mirrors.huaweicloud.com/repository/pypi/simple**   

      4.  安装python3-opencv  
    **sudo apt-get install python3-opencv**     
   - 5.PyAv   
     1.安装依赖   
      **sudo apt install libavdevice-dev libavfilter-dev**    
     2.进入PyAV      
       **git clone https://gitee.com/mirrors/PyAV.git    
        cd PyAV**    
     3.进行编译      
       python3 setup.py build --ffmpeg-dir=/home/HwHiAiUser/ascend_ddk/x86     

2.删除无用的安装包   

3.将容器打包成镜像    
 **docker commit -m "description" -a "author_info"  （容器id或者名称）“镜像的仓库名”**   
上图中容器id为72c6acc5a327，用户也可以用docker ps来查看正在运行的容器id，docker ps -a查看所有容器
-m 和-a 可以不写
      
4.打包成镜像后就可以使用命令进入容器运行样例了。   
AscendDocker Runtime默认挂载的内容如[AscendDocker Runtime](https://support.huaweicloud.com/instg-container-image202/atlasdo_03_0027.html)默认挂载内容所示。若用户在宿主机安装驱动时采用的是指定路径方式，需自行挂载所需目录和文件。命令示例如下（请根据实际情况修改）：   

  **docker run -it -e ASCEND_VISIBLE_DEVICES=xxx -v \\${install_path}/driver:${install_path}/driver -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi image-name** 

其中${install_path}为驱动安装路径。  
![输入图片说明](https://images.gitee.com/uploads/images/2021/0318/152256_790a9ef8_7985487.png "屏幕截图.png")