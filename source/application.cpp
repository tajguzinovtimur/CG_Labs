#include "application.hpp"
#include <imgui.h>
#include <png.h>
#include <cstddef>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace application {
namespace {
constexpr float PI = 3.14159265358979323846f;
struct Vec3 { float x,y,z; };
Vec3 operator+(Vec3 a, Vec3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
Vec3 operator-(Vec3 a, Vec3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
Vec3 operator*(Vec3 a,float s){return {a.x*s,a.y*s,a.z*s};}
float dot(Vec3 a,Vec3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Vec3 cross(Vec3 a,Vec3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec3 norm(Vec3 v){float l=std::sqrt(dot(v,v));return v*(1.f/l);}

struct Vertex {float xyz[3];float normal[3];float uv[2];};

struct alignas(16) Uniform {
 float translation[4], rotation[4], scaling[4];
 float cameraPosition[4], cameraRotation[4], projection[4];
 float lightDirection[4], lightColor[4], ambient[4];
 float specular[4];
 float lightVP[16];
};
static_assert(sizeof(Uniform)==224);
struct Buffer {VkBuffer handle=VK_NULL_HANDLE;VmaAllocation allocation=nullptr;};
Buffer vertexBuffer,indexBuffer,uniformBuffer;
constexpr uint32_t modelCount=3;
VkDeviceSize uniformStride=0;
VkImage textureImage=VK_NULL_HANDLE;
VmaAllocation textureAllocation=nullptr;
VkImageView textureView=VK_NULL_HANDLE;
VkSampler textureSampler=VK_NULL_HANDLE;
VkDescriptorSetLayout setLayout=VK_NULL_HANDLE;
VkDescriptorPool descriptorPool=VK_NULL_HANDLE;
VkDescriptorSet descriptorSet=VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout=VK_NULL_HANDLE;
VkPipeline pipeline=VK_NULL_HANDLE;
uint32_t indexCount=0;
constexpr uint32_t shadowSize=2048;
VkImage shadowImage=VK_NULL_HANDLE;
VmaAllocation shadowAllocation=nullptr;
VkImageView shadowView=VK_NULL_HANDLE;
VkSampler shadowSampler=VK_NULL_HANDLE;
VkFormat shadowFormat=VK_FORMAT_UNDEFINED;
VkPipeline shadowPipeline=VK_NULL_HANDLE;
bool shadowInitialized=false;
float shadowExtent=8.f, depthBias=1.25f, slopeBias=1.75f;
using Mat4=std::array<float,16>;
Mat4 lookAt(Vec3 eye,Vec3 target){
 // View depth increases along the light rays.
 Vec3 forward=norm(target-eye);
 Vec3 right=norm(cross(forward,std::abs(forward.y)>.98f?Vec3{0,0,1}:Vec3{0,1,0}));
 Vec3 up=cross(right,forward);
 return {right.x,up.x,forward.x,0, right.y,up.y,forward.y,0,
         right.z,up.z,forward.z,0, -dot(right,eye),-dot(up,eye),-dot(forward,eye),1};
}
Mat4 orthographic(float extent,float farPlane){
 // Vulkan NDC: depth [0,1], Y flipped for a positive viewport height.
 return {1.f/extent,0,0,0, 0,-1.f/extent,0,0, 0,0,1.f/farPlane,0, 0,0,0,1};
}
void lightMatrix(float* m, Vec3 d){
 Mat4 view=lookAt(d*(-15.f),{0,0,0}), projection=orthographic(shadowExtent,30.f);
 for(int col=0;col<4;++col)for(int row=0;row<4;++row){
  m[col*4+row]=0;
  for(int k=0;k<4;++k)m[col*4+row]+=projection[k*4+row]*view[col*4+k];
 }
}
float position[3]={0,0,0}, rotation[3]={15,25,0}, scale[3]={1,1,1};
float cameraPosition[3]={0,3,10}, cameraRotation[3]={-17,0,0}, fov=55.f;
float lightDirection[3]={-0.6f,-0.8f,-1.f};
float lightColor[3]={1,1,1}, lightIntensity=1.f;
float ambientColor[3]={1,1,1}, ambientIntensity=.18f;
float specular[3]={1,1,1}, shininess=32.f;

void check(VkResult code,const char* where){if(code!=VK_SUCCESS)throw std::runtime_error(where);}
Buffer makeBuffer(VkDeviceSize size,VkBufferUsageFlags usage,const void* data=nullptr,bool deviceLocal=false){
 auto& c=graphics::internal::context;
 VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
 info.size=size;info.usage=usage;info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
 VmaAllocationCreateInfo ai{};
 ai.usage=deviceLocal?VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE:VMA_MEMORY_USAGE_AUTO;
 if(deviceLocal)ai.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
 else ai.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
 Buffer b{};
 check(vmaCreateBuffer(c.allocator,&info,&ai,&b.handle,&b.allocation,nullptr),"vmaCreateBuffer");
 if(data){void* mapped=nullptr;check(vmaMapMemory(c.allocator,b.allocation,&mapped),"vmaMapMemory");
   std::memcpy(mapped,data,size);vmaFlushAllocation(c.allocator,b.allocation,0,size);
   vmaUnmapMemory(c.allocator,b.allocation);}
 return b;
}
void destroyBuffer(Buffer& b){auto& c=graphics::internal::context;
 if(b.handle)vmaDestroyBuffer(c.allocator,b.handle,b.allocation);
 b={};}
// One-time GPU transfer, completed before the staging buffer is destroyed.
template<class Record> void transfer(Record record){
 auto& c=graphics::internal::context;
 VkCommandPool pool=VK_NULL_HANDLE;
 VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
 pi.queueFamilyIndex=c.graphics_queue_index;pi.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
 check(vkCreateCommandPool(c.device,&pi,nullptr,&pool),"transfer pool");
 try{
  VkCommandBuffer cmd=VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
  check(vkAllocateCommandBuffers(c.device,&ai,&cmd),"transfer command buffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd,&bi),"begin transfer");record(cmd);
  check(vkEndCommandBuffer(cmd),"end transfer");
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
  check(vkQueueSubmit(c.graphics_queue,1,&si,VK_NULL_HANDLE),"submit transfer");
  check(vkQueueWaitIdle(c.graphics_queue),"wait transfer");
 }catch(...){vkDestroyCommandPool(c.device,pool,nullptr);throw;}
 vkDestroyCommandPool(c.device,pool,nullptr);
}
Buffer uploadGeometry(VkDeviceSize size,VkBufferUsageFlags usage,const void* data){
 Buffer staging=makeBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,data), result{};
 try{
  result=makeBuffer(size,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT,nullptr,true);
  transfer([&](VkCommandBuffer cmd){
   VkBufferCopy copy{0,0,size};vkCmdCopyBuffer(cmd,staging.handle,result.handle,1,&copy);
   VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
   barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
   barrier.dstAccessMask=usage==VK_BUFFER_USAGE_VERTEX_BUFFER_BIT?VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT:VK_ACCESS_INDEX_READ_BIT;
   barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
   barrier.buffer=result.handle;barrier.size=VK_WHOLE_SIZE;
   vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,0,0,nullptr,1,&barrier,0,nullptr);
  });
 }catch(...){destroyBuffer(staging);destroyBuffer(result);throw;}
 destroyBuffer(staging);return result;
}
void loadTexture(){
 auto& c=graphics::internal::context;
 png_image png{};png.version=PNG_IMAGE_VERSION;
 if(!png_image_begin_read_from_file(&png,"textures/brick.png")){
  std::string msg=png.message;png_image_free(&png);throw std::runtime_error("PNG: "+msg);
 }
 png.format=PNG_FORMAT_RGBA;
 std::vector<unsigned char> pixels(PNG_IMAGE_SIZE(png));
 if(!png_image_finish_read(&png,nullptr,pixels.data(),0,nullptr)){
  std::string msg=png.message;png_image_free(&png);throw std::runtime_error("PNG: "+msg);
 }
 uint32_t w=png.width,h=png.height;png_image_free(&png);
 VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
 ii.imageType=VK_IMAGE_TYPE_2D;ii.format=VK_FORMAT_R8G8B8A8_UNORM;ii.extent={w,h,1};
 ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;ii.tiling=VK_IMAGE_TILING_OPTIMAL;
 ii.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
 ii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
 VmaAllocationCreateInfo ai{};ai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;ai.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
 check(vmaCreateImage(c.allocator,&ii,&ai,&textureImage,&textureAllocation,nullptr),"texture image");
 Buffer staging=makeBuffer(pixels.size(),VK_BUFFER_USAGE_TRANSFER_SRC_BIT,pixels.data());
 try{transfer([&](VkCommandBuffer cmd){
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED;barrier.newLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
  barrier.image=textureImage;barrier.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
  vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,1,&barrier);
  VkBufferImageCopy copy{};copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};copy.imageExtent={w,h,1};
  vkCmdCopyBufferToImage(cmd,staging.handle,textureImage,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
  barrier.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;barrier.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&barrier);
 });}catch(...){destroyBuffer(staging);throw;}
 destroyBuffer(staging);
 VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=textureImage;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;
 vi.format=ii.format;vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
 check(vkCreateImageView(c.device,&vi,nullptr,&textureView),"texture view");
 VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.magFilter=si.minFilter=VK_FILTER_LINEAR;
 si.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
 check(vkCreateSampler(c.device,&si,nullptr,&textureSampler),"texture sampler");
}
void writeUniform(Buffer b,const Uniform& u,uint32_t model){auto& c=graphics::internal::context;void* p=nullptr;
 check(vmaMapMemory(c.allocator,b.allocation,&p),"map uniform");
 auto offset=uniformStride*model;
 std::memcpy(static_cast<unsigned char*>(p)+offset,&u,sizeof(u));vmaFlushAllocation(c.allocator,b.allocation,offset,sizeof(u));
 vmaUnmapMemory(c.allocator,b.allocation);
}
std::vector<char> loadFile(const char* path){std::ifstream f(path,std::ios::binary|std::ios::ate);
 if(!f)throw std::runtime_error(std::string("Cannot open shader: ")+path+" (run from project root)");
 auto n=f.tellg();std::vector<char> bytes(static_cast<size_t>(n));f.seekg(0);f.read(bytes.data(),n);return bytes;}
VkShaderModule shader(const char* path){auto bytes=loadFile(path);
 if(bytes.size()%4)throw std::runtime_error("Invalid SPIR-V size");
 VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
 ci.codeSize=bytes.size();ci.pCode=reinterpret_cast<const uint32_t*>(bytes.data());
 VkShaderModule result=VK_NULL_HANDLE;
 check(vkCreateShaderModule(graphics::internal::context.device,&ci,nullptr,&result),"shader module");return result;
}
void generateDodecahedron(std::vector<Vertex>& vertices,std::vector<uint32_t>& indices){

 constexpr float phi=1.61803398875f;
 std::vector<Vec3> ico={
 {-1,phi,0},{1,phi,0},{-1,-phi,0},{1,-phi,0},
 {0,-1,phi},{0,1,phi},{0,-1,-phi},{0,1,-phi},
 {phi,0,-1},{phi,0,1},{-phi,0,-1},{-phi,0,1}};
 const uint32_t faces[][3]={
 {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
 {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
 {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
 {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}};
 std::vector<Vec3> centers;
 for(auto& f:faces)centers.push_back(norm((ico[f[0]]+ico[f[1]]+ico[f[2]])*(1.f/3.f))*1.55f);
 for(uint32_t i=0;i<ico.size();++i){
  Vec3 normal=norm(ico[i]);
  Vec3 axis=norm(cross(normal,(std::abs(normal.z)<.9f)?Vec3{0,0,1}:Vec3{0,1,0}));
  Vec3 axis2=cross(normal,axis);
  struct Around{float angle;uint32_t id;};std::vector<Around> ring;
  for(uint32_t j=0;j<20;j++){
   const auto& f=faces[j];if(f[0]!=i&&f[1]!=i&&f[2]!=i)continue;
   Vec3 p=centers[j]-normal*dot(centers[j],normal);
   ring.push_back({std::atan2(dot(p,axis2),dot(p,axis)),j});
  }
  std::sort(ring.begin(),ring.end(),[](auto a,auto b){return a.angle<b.angle;});
  if(ring.size()!=5)throw std::runtime_error("Incorrect dodecahedron topology");
  // Each pentagon has its own outward normal, shared by its five vertices.
  uint32_t base=static_cast<uint32_t>(vertices.size());
  for(const auto& item:ring){
   Vec3 v=centers[item.id];
   vertices.push_back({{v.x,v.y,v.z},{normal.x,normal.y,normal.z},
     {.5f+.48f*std::cos(item.angle),.5f-.48f*std::sin(item.angle)}});
  }
  for(uint32_t j=1;j+1<ring.size();++j){
   uint32_t a=base,b=base+j,c=base+j+1;
   if(dot(cross(centers[ring[j].id]-centers[ring[0].id],
                centers[ring[j+1].id]-centers[ring[0].id]),normal)<0)std::swap(b,c);
   indices.insert(indices.end(),{a,b,c});
  }
 }
 if(vertices.size()!=60||indices.size()!=108)throw std::runtime_error("Incorrect mesh size");
}
void makeShadowImage(){
 auto& c=graphics::internal::context;
 for(VkFormat fmt:{VK_FORMAT_D32_SFLOAT,VK_FORMAT_D16_UNORM}){
  VkFormatProperties props{};vkGetPhysicalDeviceFormatProperties(c.physical_device,fmt,&props);
  constexpr VkFormatFeatureFlags needed=VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
  if((props.optimalTilingFeatures&needed)==needed){shadowFormat=fmt;break;}
 }
 if(shadowFormat==VK_FORMAT_UNDEFINED)throw std::runtime_error("No sampled depth format");
 VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ii.imageType=VK_IMAGE_TYPE_2D;ii.format=shadowFormat;
 ii.extent={shadowSize,shadowSize,1};ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;
 ii.tiling=VK_IMAGE_TILING_OPTIMAL;ii.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
 ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
 VmaAllocationCreateInfo ai{};ai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
 check(vmaCreateImage(c.allocator,&ii,&ai,&shadowImage,&shadowAllocation,nullptr),"shadow image");
 VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=shadowImage;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;
 vi.format=shadowFormat;vi.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
 check(vkCreateImageView(c.device,&vi,nullptr,&shadowView),"shadow view");
 VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.magFilter=si.minFilter=VK_FILTER_NEAREST;
 si.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
 si.borderColor=VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;si.compareEnable=VK_TRUE;si.compareOp=VK_COMPARE_OP_LESS;
 check(vkCreateSampler(c.device,&si,nullptr,&shadowSampler),"shadow sampler");
}
void shadowBarrier(VkCommandBuffer cmd,bool toDepth){
 VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
 b.image=shadowImage;b.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
 b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
 constexpr auto depthStages=VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
 if(toDepth){
  b.oldLayout=shadowInitialized?VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  b.srcAccessMask=shadowInitialized?VK_ACCESS_SHADER_READ_BIT:0;
  b.dstAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,shadowInitialized?VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT:VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,depthStages,0,0,nullptr,0,nullptr,1,&b);
 }else{
  b.oldLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;b.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
  b.srcAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd,depthStages,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&b);
  shadowInitialized=true;
 }
}
void makePipeline(bool shadow=false){
 auto& c=graphics::internal::context;
 VkShaderModule vert=shader(shadow?"shaders/shadow.vert.spv":"shaders/dodeca.vert.spv"),frag=VK_NULL_HANDLE;
 try{if(!shadow)frag=shader("shaders/dodeca.frag.spv");}catch(...){vkDestroyShaderModule(c.device,vert,nullptr);throw;}
 VkPipelineShaderStageCreateInfo stages[2]{};
 for(int i=0;i<2;++i){stages[i].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[i].stage=i?VK_SHADER_STAGE_FRAGMENT_BIT:VK_SHADER_STAGE_VERTEX_BIT;
  stages[i].module=i?frag:vert;stages[i].pName="main";}
 VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
 VkVertexInputAttributeDescription attrs[3]={{0,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,xyz)},{1,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,normal)},{2,0,VK_FORMAT_R32G32_SFLOAT,offsetof(Vertex,uv)}};
 VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
 input.vertexBindingDescriptionCount=1;input.pVertexBindingDescriptions=&binding;
 input.vertexAttributeDescriptionCount=shadow?1:3;input.pVertexAttributeDescriptions=attrs;
 VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};viewport.viewportCount=1;viewport.scissorCount=1;
 VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
 raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1.f;raster.depthBiasEnable=shadow?VK_TRUE:VK_FALSE;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
 depth.depthTestEnable=VK_TRUE;depth.depthWriteEnable=VK_TRUE;depth.depthCompareOp=VK_COMPARE_OP_LESS_OR_EQUAL;
 VkPipelineColorBlendAttachmentState attachment{};attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
 VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=shadow?0:1;blend.pAttachments=shadow?nullptr:&attachment;
 VkDynamicState dynamicStates[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_DEPTH_BIAS};
 VkPipelineDynamicStateCreateInfo dynamics{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};dynamics.dynamicStateCount=shadow?3:2;dynamics.pDynamicStates=dynamicStates;
 VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
 ci.stageCount=shadow?1:2;ci.pStages=stages;ci.pVertexInputState=&input;ci.pInputAssemblyState=&assembly;
 ci.pViewportState=&viewport;ci.pRasterizationState=&raster;ci.pMultisampleState=&ms;
 ci.pDepthStencilState=&depth;ci.pColorBlendState=&blend;ci.pDynamicState=&dynamics;
 ci.layout=pipelineLayout;ci.renderPass=shadow?VK_NULL_HANDLE:c.render_pass;ci.subpass=0;
 VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
 rendering.depthAttachmentFormat=shadowFormat;
 if(shadow)ci.pNext=&rendering;
 auto result=vkCreateGraphicsPipelines(c.device,VK_NULL_HANDLE,1,&ci,nullptr,shadow?&shadowPipeline:&pipeline);
 if(frag)vkDestroyShaderModule(c.device,frag,nullptr);vkDestroyShaderModule(c.device,vert,nullptr);
 check(result,"vkCreateGraphicsPipelines");
}
} // namespace

bool initialize(){
 try{
  auto& c=graphics::internal::context;
  std::vector<Vertex> vertices;std::vector<uint32_t> indices;
  generateDodecahedron(vertices,indices);indexCount=uint32_t(indices.size());
  uint32_t base=uint32_t(vertices.size());
  vertices.insert(vertices.end(),{
   {{-6,0,-6},{0,1,0},{0,0}},{{6,0,-6},{0,1,0},{1,0}},
   {{6,0,6},{0,1,0},{1,1}},{{-6,0,6},{0,1,0},{0,1}}});
  indices.insert(indices.end(),{base,base+2,base+1,base,base+3,base+2});
  vertexBuffer=uploadGeometry(vertices.size()*sizeof(Vertex),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,vertices.data());
  indexBuffer=uploadGeometry(indices.size()*sizeof(uint32_t),VK_BUFFER_USAGE_INDEX_BUFFER_BIT,indices.data());
  VkDescriptorSetLayoutBinding ub{};ub.binding=0;ub.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  ub.descriptorCount=1;ub.stageFlags=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
  loadTexture();makeShadowImage();
  VkDescriptorSetLayoutBinding bindings[]={ub,{1,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr}};
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=3;sl.pBindings=bindings;
  check(vkCreateDescriptorSetLayout(c.device,&sl,nullptr,&setLayout),"descriptor layout");
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&setLayout;
  check(vkCreatePipelineLayout(c.device,&pl,nullptr,&pipelineLayout),"pipeline layout");
  VkDescriptorPoolSize poolSize[]={{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,2}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=2;dp.pPoolSizes=poolSize;
  check(vkCreateDescriptorPool(c.device,&dp,nullptr,&descriptorPool),"descriptor pool");
  VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool=descriptorPool;alloc.descriptorSetCount=1;alloc.pSetLayouts=&setLayout;
  check(vkAllocateDescriptorSets(c.device,&alloc,&descriptorSet),"descriptor set");
  VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(c.physical_device,&props);
  auto alignment=props.limits.minUniformBufferOffsetAlignment;
  uniformStride=(sizeof(Uniform)+alignment-1)&~(alignment-1);
  uniformBuffer=makeBuffer(uniformStride*modelCount,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
  VkDescriptorBufferInfo bufferInfo{uniformBuffer.handle,0,sizeof(Uniform)};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet=descriptorSet;write.dstBinding=0;write.descriptorCount=1;
  write.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;write.pBufferInfo=&bufferInfo;
  VkDescriptorImageInfo imageInfo{textureSampler,textureView,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet imageWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  imageWrite.dstSet=descriptorSet;imageWrite.dstBinding=1;imageWrite.descriptorCount=1;
  imageWrite.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;imageWrite.pImageInfo=&imageInfo;
  VkDescriptorImageInfo shadowInfo{shadowSampler,shadowView,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet shadowWrite=imageWrite;shadowWrite.dstBinding=2;shadowWrite.pImageInfo=&shadowInfo;
  VkWriteDescriptorSet writes[]={write,imageWrite,shadowWrite};vkUpdateDescriptorSets(c.device,3,writes,0,nullptr);
  makePipeline();makePipeline(true);return true;
 }catch(const std::exception& e){std::cerr<<"CG Lab #4 init: "<<e.what()<<'\n';shutdown();return false;}
}
void shutdown(){
 auto& c=graphics::internal::context;vkDeviceWaitIdle(c.device);
 if(shadowPipeline)vkDestroyPipeline(c.device,shadowPipeline,nullptr);
 if(pipeline)vkDestroyPipeline(c.device,pipeline,nullptr);
 if(pipelineLayout)vkDestroyPipelineLayout(c.device,pipelineLayout,nullptr);
 if(descriptorPool)vkDestroyDescriptorPool(c.device,descriptorPool,nullptr);
 if(setLayout)vkDestroyDescriptorSetLayout(c.device,setLayout,nullptr);
 if(shadowSampler)vkDestroySampler(c.device,shadowSampler,nullptr);
 if(shadowView)vkDestroyImageView(c.device,shadowView,nullptr);
 if(shadowImage)vmaDestroyImage(c.allocator,shadowImage,shadowAllocation);
 if(textureSampler)vkDestroySampler(c.device,textureSampler,nullptr);
 if(textureView)vkDestroyImageView(c.device,textureView,nullptr);
 if(textureImage)vmaDestroyImage(c.allocator,textureImage,textureAllocation);
 if(uniformBuffer.handle)vmaDestroyBuffer(c.allocator,uniformBuffer.handle,uniformBuffer.allocation);
 if(indexBuffer.handle)vmaDestroyBuffer(c.allocator,indexBuffer.handle,indexBuffer.allocation);
 if(vertexBuffer.handle)vmaDestroyBuffer(c.allocator,vertexBuffer.handle,vertexBuffer.allocation);
}
void update(double){
 ImGui::SetNextWindowSize(ImVec2(350,0),ImGuiCond_FirstUseEver);
 ImGui::Begin("CG Lab 4 | Variant 22: Dodecahedron");
 ImGui::Text("2 models + floor | Shadow mapping");
 if(ImGui::CollapsingHeader("Camera",ImGuiTreeNodeFlags_DefaultOpen)){
  ImGui::DragFloat3("Camera position",cameraPosition,.05f);
  ImGui::SliderFloat3("Camera rotation (deg)",cameraRotation,-180.f,180.f);
  ImGui::SliderFloat("Field of view",&fov,25.f,100.f,"%.0f deg");
  if(ImGui::Button("Reset camera")){
   cameraPosition[0]=0;cameraPosition[1]=3;cameraPosition[2]=10;
   cameraRotation[0]=-17;cameraRotation[1]=cameraRotation[2]=0;fov=55;
  }
 }
 if(ImGui::CollapsingHeader("Directional light",ImGuiTreeNodeFlags_DefaultOpen)){
  ImGui::SliderFloat3("Ray direction",lightDirection,-1.f,1.f);
  ImGui::ColorEdit3("Light color",lightColor);
  ImGui::SliderFloat("Light intensity",&lightIntensity,0.f,3.f);
 }
 if(ImGui::CollapsingHeader("Shadow mapping",ImGuiTreeNodeFlags_DefaultOpen)){
  ImGui::SliderFloat("Orthographic half extent",&shadowExtent,3.f,16.f);
  ImGui::SliderFloat("Depth bias",&depthBias,0.f,8.f);
  ImGui::SliderFloat("Slope bias",&slopeBias,0.f,5.f);
 }
 if(ImGui::CollapsingHeader("Ambient light",ImGuiTreeNodeFlags_DefaultOpen)){
  ImGui::ColorEdit3("Ambient color",ambientColor);
  ImGui::SliderFloat("Ambient intensity",&ambientIntensity,0.f,1.f);
 }
 if(ImGui::CollapsingHeader("Material",ImGuiTreeNodeFlags_DefaultOpen)){
  ImGui::Text("Albedo: textures/brick.png");
  ImGui::ColorEdit3("Specular color",specular);
  ImGui::SliderFloat("Shininess",&shininess,1.f,128.f);
 }
 if(ImGui::CollapsingHeader("Model")){
  ImGui::DragFloat3("Model position",position,.05f);
  ImGui::SliderFloat3("Model rotation (deg)",rotation,-180.f,180.f);
  ImGui::SliderFloat3("Model scale",scale,.1f,3.f);
 }
 ImGui::End();
}
void render(const graphics::internal::FrameData& fd){
 auto& c=graphics::internal::context;
 if(!fd.command_buffer)return;
 Uniform u{};
 for(int j=0;j<3;j++){
  u.translation[j]=position[j];u.rotation[j]=rotation[j]*PI/180.f;
  u.scaling[j]=scale[j];u.cameraPosition[j]=cameraPosition[j];
  u.cameraRotation[j]=cameraRotation[j]*PI/180.f;
  u.lightDirection[j]=lightDirection[j];u.lightColor[j]=lightColor[j];
  u.ambient[j]=ambientColor[j];u.specular[j]=specular[j];
 }
 u.projection[0]=fov*PI/180.f;
 u.projection[1]=float(std::max(1u,c.swapchain_extent.width))/float(std::max(1u,c.swapchain_extent.height));
 u.lightColor[3]=lightIntensity;u.ambient[3]=ambientIntensity;u.specular[3]=shininess;
 Vec3 d{lightDirection[0],lightDirection[1],lightDirection[2]};
 if(dot(d,d)<1e-8f)d={-.6f,-.8f,-1.f};
 d=norm(d);u.lightDirection[0]=d.x;u.lightDirection[1]=d.y;u.lightDirection[2]=d.z;
 lightMatrix(u.lightVP,d);
 for(uint32_t i=0;i<modelCount;++i){
  Uniform model=u;model.translation[0]+=(i==0?-1.7f:1.7f);model.rotation[1]+=i*.5f;
  if(i==2){for(int j=0;j<3;++j){model.translation[j]=model.rotation[j]=0;model.scaling[j]=1;}
   model.translation[1]=-1.8f;model.specular[0]=model.specular[1]=model.specular[2]=0;model.translation[3]=1;}

  writeUniform(uniformBuffer,model,i);
 }
 check(vkResetCommandBuffer(fd.command_buffer,0),"reset command buffer");
 VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
 check(vkBeginCommandBuffer(fd.command_buffer,&begin),"begin command buffer");
 auto cmd=fd.command_buffer;
 auto drawScene=[&](VkPipeline active){
  vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,active);
  VkDeviceSize offset=0;vkCmdBindVertexBuffers(cmd,0,1,&vertexBuffer.handle,&offset);
  vkCmdBindIndexBuffer(cmd,indexBuffer.handle,0,VK_INDEX_TYPE_UINT32);
  for(uint32_t i=0;i<modelCount;++i){
   uint32_t dynamicOffset=static_cast<uint32_t>(uniformStride*i);
   vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,0,1,&descriptorSet,1,&dynamicOffset);
   vkCmdDrawIndexed(cmd,i==2?6:indexCount,1,i==2?indexCount:0,0,0);
  }
 };
 shadowBarrier(cmd,true);
 VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
 depthAttachment.imageView=shadowView;depthAttachment.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
 depthAttachment.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;depthAttachment.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
 depthAttachment.clearValue.depthStencil={1.f,0};
 VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};rendering.renderArea.extent={shadowSize,shadowSize};
 rendering.layerCount=1;rendering.pDepthAttachment=&depthAttachment;
 vkCmdBeginRendering(cmd,&rendering);
 VkViewport sv{0,0,float(shadowSize),float(shadowSize),0,1};VkRect2D sr{{0,0},{shadowSize,shadowSize}};
 vkCmdSetViewport(cmd,0,1,&sv);vkCmdSetScissor(cmd,0,1,&sr);vkCmdSetDepthBias(cmd,depthBias,0,slopeBias);
 drawScene(shadowPipeline);
 vkCmdEndRendering(cmd);shadowBarrier(cmd,false);
 VkClearValue clear[2]{};clear[0].color.float32[0]=.055f;clear[0].color.float32[1]=.075f;
 clear[0].color.float32[2]=.105f;clear[0].color.float32[3]=1.f;clear[1].depthStencil.depth=1.f;
 VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};pass.renderPass=c.render_pass;
 pass.framebuffer=fd.framebuffer;pass.renderArea.extent=c.swapchain_extent;pass.clearValueCount=2;pass.pClearValues=clear;
 vkCmdBeginRenderPass(fd.command_buffer,&pass,VK_SUBPASS_CONTENTS_INLINE);
 VkViewport viewport{};viewport.width=float(c.swapchain_extent.width);viewport.height=float(c.swapchain_extent.height);
 viewport.minDepth=0;viewport.maxDepth=1;
 VkRect2D scissor{};scissor.extent=c.swapchain_extent;
 vkCmdSetViewport(fd.command_buffer,0,1,&viewport);vkCmdSetScissor(fd.command_buffer,0,1,&scissor);
 drawScene(pipeline);
 vkCmdEndRenderPass(fd.command_buffer);
 check(vkEndCommandBuffer(fd.command_buffer),"end command buffer");
}
} // namespace application
