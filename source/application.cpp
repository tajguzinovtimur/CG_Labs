#include "application.hpp"
#include <imgui.h>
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

struct Vertex {float xyz[3];float rgb[3];};

struct alignas(16) Uniform {
 float translation[4]; float rotation[4]; float scaling[4];
 float tint[4]; float camera[4]; float options[4];
};
struct Buffer {VkBuffer handle=VK_NULL_HANDLE;VmaAllocation allocation=nullptr;};
struct Object {
 Buffer ubo;
 VkDescriptorSet set=VK_NULL_HANDLE;
 float pos[3]={0,0,0}, rot[3]={0,0,0},scale[3]={1,1,1};
 float tint[3]={1,1,1};
};
Buffer vertexBuffer,indexBuffer;
VkDescriptorSetLayout setLayout=VK_NULL_HANDLE;
VkDescriptorPool descriptorPool=VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout=VK_NULL_HANDLE;
VkPipeline pipeline=VK_NULL_HANDLE;
std::array<Object,2> objects;
uint32_t indexCount=0;
bool perspective=true,animate=true,secondObject=true,procedural=true;
float speed=0.65f,radius=1.4f,vertical=0.4f,spin=70.f,fov=55.f,orthoSize=4.8f;
float cameraDistance=7.5f,phase=0.f;
double lastTime=-1.0;

void check(VkResult code,const char* where){if(code!=VK_SUCCESS)throw std::runtime_error(where);}
Buffer makeBuffer(VkDeviceSize size,VkBufferUsageFlags usage,const void* data=nullptr){
 auto& c=graphics::internal::context;
 VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
 info.size=size;info.usage=usage;info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
 VmaAllocationCreateInfo ai{};
 ai.usage=VMA_MEMORY_USAGE_AUTO;
 ai.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
 Buffer b{};
 check(vmaCreateBuffer(c.allocator,&info,&ai,&b.handle,&b.allocation,nullptr),"vmaCreateBuffer");
 if(data){void* mapped=nullptr;check(vmaMapMemory(c.allocator,b.allocation,&mapped),"vmaMapMemory");
   std::memcpy(mapped,data,size);vmaFlushAllocation(c.allocator,b.allocation,0,size);
   vmaUnmapMemory(c.allocator,b.allocation);}
 return b;
}
void writeUniform(Buffer b,const Uniform& u){auto& c=graphics::internal::context;void* p=nullptr;
 check(vmaMapMemory(c.allocator,b.allocation,&p),"map uniform");
 std::memcpy(p,&u,sizeof(u));vmaFlushAllocation(c.allocator,b.allocation,0,sizeof(u));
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
 for(Vec3 v:centers){
  auto color=[](float x){return 0.25f+0.75f*(x+1.55f)/3.10f;};
  vertices.push_back({{v.x,v.y,v.z},{color(v.x),color(v.y),color(v.z)}});
 }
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
  for(size_t j=1;j+1<ring.size();++j){
   uint32_t a=ring[0].id,b=ring[j].id,c=ring[j+1].id;
   if(dot(cross(centers[b]-centers[a],centers[c]-centers[a]),normal)<0)std::swap(b,c);
   indices.insert(indices.end(),{a,b,c});
  }
 }
 if(vertices.size()!=20||indices.size()!=108)throw std::runtime_error("Incorrect mesh size");
}
void makePipeline(){
 auto& c=graphics::internal::context;
 VkShaderModule vert=shader("shaders/dodeca.vert.spv"),frag=VK_NULL_HANDLE;
 try{frag=shader("shaders/dodeca.frag.spv");}catch(...){vkDestroyShaderModule(c.device,vert,nullptr);throw;}
 VkPipelineShaderStageCreateInfo stages[2]{};
 for(int i=0;i<2;++i){stages[i].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[i].stage=i?VK_SHADER_STAGE_FRAGMENT_BIT:VK_SHADER_STAGE_VERTEX_BIT;
  stages[i].module=i?frag:vert;stages[i].pName="main";}
 VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
 VkVertexInputAttributeDescription attrs[2]={{0,0,VK_FORMAT_R32G32B32_SFLOAT,0},{1,0,VK_FORMAT_R32G32B32_SFLOAT,12}};
 VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
 input.vertexBindingDescriptionCount=1;input.pVertexBindingDescriptions=&binding;
 input.vertexAttributeDescriptionCount=2;input.pVertexAttributeDescriptions=attrs;
 VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};viewport.viewportCount=1;viewport.scissorCount=1;
 VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
 raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1.f;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
 depth.depthTestEnable=VK_TRUE;depth.depthWriteEnable=VK_TRUE;depth.depthCompareOp=VK_COMPARE_OP_LESS_OR_EQUAL;
 VkPipelineColorBlendAttachmentState attachment{};attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
 VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=1;blend.pAttachments=&attachment;
 VkDynamicState dynamicStates[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
 VkPipelineDynamicStateCreateInfo dynamics{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};dynamics.dynamicStateCount=2;dynamics.pDynamicStates=dynamicStates;
 VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
 ci.stageCount=2;ci.pStages=stages;ci.pVertexInputState=&input;ci.pInputAssemblyState=&assembly;
 ci.pViewportState=&viewport;ci.pRasterizationState=&raster;ci.pMultisampleState=&ms;
 ci.pDepthStencilState=&depth;ci.pColorBlendState=&blend;ci.pDynamicState=&dynamics;
 ci.layout=pipelineLayout;ci.renderPass=c.render_pass;ci.subpass=0;
 auto result=vkCreateGraphicsPipelines(c.device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);
 vkDestroyShaderModule(c.device,frag,nullptr);vkDestroyShaderModule(c.device,vert,nullptr);
 check(result,"vkCreateGraphicsPipelines");
}
} // namespace

bool initialize(){
 try{
  auto& c=graphics::internal::context;
  std::vector<Vertex> vertices;std::vector<uint32_t> indices;
  generateDodecahedron(vertices,indices);indexCount=uint32_t(indices.size());
  vertexBuffer=makeBuffer(vertices.size()*sizeof(Vertex),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,vertices.data());
  indexBuffer=makeBuffer(indices.size()*sizeof(uint32_t),VK_BUFFER_USAGE_INDEX_BUFFER_BIT,indices.data());
  VkDescriptorSetLayoutBinding ub{};ub.binding=0;ub.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  ub.descriptorCount=1;ub.stageFlags=VK_SHADER_STAGE_VERTEX_BIT;
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=1;sl.pBindings=&ub;
  check(vkCreateDescriptorSetLayout(c.device,&sl,nullptr,&setLayout),"descriptor layout");
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&setLayout;
  check(vkCreatePipelineLayout(c.device,&pl,nullptr,&pipelineLayout),"pipeline layout");
  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,2};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=2;dp.poolSizeCount=1;dp.pPoolSizes=&poolSize;
  check(vkCreateDescriptorPool(c.device,&dp,nullptr,&descriptorPool),"descriptor pool");
  std::array<VkDescriptorSetLayout,2> layouts={setLayout,setLayout};
  VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool=descriptorPool;alloc.descriptorSetCount=2;alloc.pSetLayouts=layouts.data();
  std::array<VkDescriptorSet,2> sets{};
  check(vkAllocateDescriptorSets(c.device,&alloc,sets.data()),"descriptor sets");
  for(size_t i=0;i<2;i++){
   objects[i].ubo=makeBuffer(sizeof(Uniform),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
   objects[i].set=sets[i];
   VkDescriptorBufferInfo bufferInfo{objects[i].ubo.handle,0,sizeof(Uniform)};
   VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
   write.dstSet=sets[i];write.dstBinding=0;write.descriptorCount=1;
   write.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;write.pBufferInfo=&bufferInfo;
   vkUpdateDescriptorSets(c.device,1,&write,0,nullptr);
  }
  objects[0].pos[0]=-1.25f;objects[1].pos[0]=1.25f;
  objects[1].scale[0]=objects[1].scale[1]=objects[1].scale[2]=0.75f;
  objects[1].tint[0]=1.f;objects[1].tint[1]=.55f;objects[1].tint[2]=.65f;
  makePipeline();return true;
 }catch(const std::exception& e){std::cerr<<"CG Lab #1 init: "<<e.what()<<'\n';return false;}
}
void shutdown(){
 auto& c=graphics::internal::context;vkDeviceWaitIdle(c.device);
 if(pipeline)vkDestroyPipeline(c.device,pipeline,nullptr);
 if(pipelineLayout)vkDestroyPipelineLayout(c.device,pipelineLayout,nullptr);
 if(descriptorPool)vkDestroyDescriptorPool(c.device,descriptorPool,nullptr);
 if(setLayout)vkDestroyDescriptorSetLayout(c.device,setLayout,nullptr);
 for(auto& o:objects)if(o.ubo.handle)vmaDestroyBuffer(c.allocator,o.ubo.handle,o.ubo.allocation);
 if(indexBuffer.handle)vmaDestroyBuffer(c.allocator,indexBuffer.handle,indexBuffer.allocation);
 if(vertexBuffer.handle)vmaDestroyBuffer(c.allocator,vertexBuffer.handle,vertexBuffer.allocation);
}
void update(double time){
 if(lastTime<0)lastTime=time;
 float dt=std::clamp(float(time-lastTime),0.f,.1f);lastTime=time;
 if(animate)phase+=dt*speed;
 ImGui::Begin("CG Lab 1 | Variant 22 (10): Dodecahedron");
 ImGui::Text("20 vertices | 12 pentagonal faces | 36 triangles");
 ImGui::Separator();
 ImGui::Checkbox("Perspective projection",&perspective);
 ImGui::SliderFloat("Field of view",&fov,25.f,100.f,"%.0f deg");
 ImGui::SliderFloat("Orthographic size",&orthoSize,2.f,12.f);
 ImGui::SliderFloat("Camera distance",&cameraDistance,4.f,18.f);
 ImGui::Checkbox("Procedural vertex colors",&procedural);
 ImGui::Checkbox("Show second object (separate descriptor set)",&secondObject);
 ImGui::Separator();
 ImGui::Checkbox("Play animation",&animate);
 ImGui::SliderFloat("Animation speed",&speed,0.f,3.f);
 ImGui::SliderFloat("Trajectory radius",&radius,0.f,3.f);
 ImGui::SliderFloat("Vertical amplitude",&vertical,0.f,2.f);
 ImGui::SliderFloat("Spin speed",&spin,-360.f,360.f,"%.0f deg/s");
 if(ImGui::Button("Reset animation"))phase=0;
 for(int i=0;i<2;i++){
  if(i==1&&!secondObject)continue;
  ImGui::PushID(i);
  if(ImGui::TreeNode(i==0?"Object 1":"Object 2")){
   ImGui::DragFloat3("Position",objects[i].pos,.02f,-5.f,5.f);
   ImGui::SliderFloat3("Rotation (degrees)",objects[i].rot,-180.f,180.f);
   ImGui::DragFloat3("Scale",objects[i].scale,.01f,.1f,3.f);
   ImGui::ColorEdit3("Color multiplier",objects[i].tint);
   ImGui::TreePop();
  }
  ImGui::PopID();
 }
 ImGui::End();
}
void render(const graphics::internal::FrameData& fd){
 auto& c=graphics::internal::context;
 if(!fd.command_buffer)return;
 const float aspect=float(c.swapchain_extent.width)/float(std::max(1u,c.swapchain_extent.height));
 for(int i=0;i<(secondObject?2:1);++i){
  auto& o=objects[i];Uniform u{};
  float t=phase+float(i)*2.0943951f;
  // Lissajous-style path, plus an independent rotation.
  u.translation[0]=o.pos[0]+(animate||phase!=0 ? radius*std::cos(t)*.55f:0.f);
  u.translation[1]=o.pos[1]+(animate||phase!=0 ? vertical*std::sin(2*t):0.f);
  u.translation[2]=o.pos[2]+(animate||phase!=0 ? radius*std::sin(t)*.4f:0.f);
  for(int j=0;j<3;j++){u.rotation[j]=o.rot[j]*PI/180.f;u.scaling[j]=std::max(.1f,o.scale[j]);u.tint[j]=o.tint[j];}
  u.rotation[1]+=phase*spin*PI/180.f;
  u.tint[3]=1.f;u.camera[0]=cameraDistance;
  u.options[0]=perspective?1.f:0.f;u.options[1]=aspect;
  u.options[2]=fov*PI/180.f;u.options[3]=orthoSize;
  // Shader selects procedural colors or white per vertex.
  u.camera[1]=procedural?1.f:0.f;
  writeUniform(o.ubo,u);
 }
 check(vkResetCommandBuffer(fd.command_buffer,0),"reset command buffer");
 VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
 check(vkBeginCommandBuffer(fd.command_buffer,&begin),"begin command buffer");
 VkClearValue clear[2]{};clear[0].color.float32[0]=.055f;clear[0].color.float32[1]=.075f;
 clear[0].color.float32[2]=.105f;clear[0].color.float32[3]=1.f;clear[1].depthStencil.depth=1.f;
 VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};pass.renderPass=c.render_pass;
 pass.framebuffer=fd.framebuffer;pass.renderArea.extent=c.swapchain_extent;pass.clearValueCount=2;pass.pClearValues=clear;
 vkCmdBeginRenderPass(fd.command_buffer,&pass,VK_SUBPASS_CONTENTS_INLINE);
 VkViewport viewport{};viewport.width=float(c.swapchain_extent.width);viewport.height=float(c.swapchain_extent.height);
 viewport.minDepth=0;viewport.maxDepth=1;
 VkRect2D scissor{};scissor.extent=c.swapchain_extent;
 vkCmdSetViewport(fd.command_buffer,0,1,&viewport);vkCmdSetScissor(fd.command_buffer,0,1,&scissor);
 vkCmdBindPipeline(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
 VkDeviceSize offset=0;vkCmdBindVertexBuffers(fd.command_buffer,0,1,&vertexBuffer.handle,&offset);
 vkCmdBindIndexBuffer(fd.command_buffer,indexBuffer.handle,0,VK_INDEX_TYPE_UINT32);
 for(int i=0;i<(secondObject?2:1);i++){
  vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,0,1,&objects[i].set,0,nullptr);
  vkCmdDrawIndexed(fd.command_buffer,indexCount,1,0,0,0);
 }
 vkCmdEndRenderPass(fd.command_buffer);
 check(vkEndCommandBuffer(fd.command_buffer),"end command buffer");
}
} // namespace application
