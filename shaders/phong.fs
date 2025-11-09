#version 330

in vec3 fragPos;
flat in vec3 normal;

out vec4 finalColor;

uniform vec3 viewPos;
uniform vec3 lightPos;
uniform vec3 lightColor;
uniform float lightIntensity;
uniform vec3 baseColor;
uniform float metallic;

void main() {
  vec3 norm = normalize(normal);
  vec3 lightDir = normalize(lightPos - fragPos);
  vec3 viewDir = normalize(viewPos - fragPos);
  vec3 reflectDir = reflect(-lightDir, norm);

  // Ambient
  float ambientStrength = 0.2 * (1.0 - metallic);
  vec3 ambient = ambientStrength * lightColor;

  // Diffuse
  float diff = max(dot(norm, lightDir), 0.0);
  vec3 diffuse = diff * lightColor;
  // Metallic tweak: stronger specular, tinted by baseColor
  float specularStrength = mix(0.4, 1.0, metallic);
  float shininess = mix(32.0, 128.0, metallic);

  float spec = pow(max(dot(viewDir, reflectDir), 0.0), shininess);
  vec3 specular =
      specularStrength * spec * mix(lightColor, baseColor, metallic);

  // Metal reflects more, diffuses less
  vec3 result = (ambient * baseColor +
                 lightIntensity * (0.3 * diffuse * baseColor + specular));
  finalColor = vec4(result, 1.0);
}
