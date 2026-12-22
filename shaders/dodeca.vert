#version 450
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inColor;
layout(location=0) out vec3 outColor;
layout(set=0,binding=0,std140) uniform ObjectUniform {
 vec4 translation;
 vec4 rotation;
 vec4 scaling;
 vec4 tint;
 vec4 camera;
 vec4 options;
} obj;
void main(){
 float cx=cos(obj.rotation.x), sx=sin(obj.rotation.x);
 float cy=cos(obj.rotation.y), sy=sin(obj.rotation.y);
 float cz=cos(obj.rotation.z), sz=sin(obj.rotation.z);
 mat3 rx=mat3(1,0,0, 0,cx,sx, 0,-sx,cx);
 mat3 ry=mat3(cy,0,-sy, 0,1,0, sy,0,cy);
 mat3 rz=mat3(cz,sz,0, -sz,cz,0, 0,0,1);
 vec3 point=rz*ry*rx*(inPosition*obj.scaling.xyz)+obj.translation.xyz;
 float z=point.z-obj.camera.x;
 float a=obj.options.y;
 const float nearPlane=.1,farPlane=100.;
 if(obj.options.x>0.5){
  float f=1./tan(obj.options.z*.5);
  gl_Position=vec4(f*point.x/a,-f*point.y,
      farPlane/(nearPlane-farPlane)*z+(farPlane*nearPlane)/(nearPlane-farPlane),-z);
 } else {
  float s=obj.options.w;
  gl_Position=vec4(point.x/(s*a),-point.y/s,
      (z+nearPlane)/(nearPlane-farPlane),1.);
 }
 outColor=mix(vec3(1),inColor, obj.camera.y)*obj.tint.rgb;
}
