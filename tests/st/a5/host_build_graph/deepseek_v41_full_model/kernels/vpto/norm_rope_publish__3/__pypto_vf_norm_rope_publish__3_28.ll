; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_norm_rope_publish__3_28(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 10560
  %3 = getelementptr float, ptr addrspace(6) %0, i64 15552
  %4 = getelementptr float, ptr addrspace(6) %0, i64 15808
  %5 = getelementptr float, ptr addrspace(6) %0, i64 2048
  %6 = getelementptr bfloat, ptr addrspace(6) %0, i64 25472
  br label %7

7:                                                ; preds = %aivscope.latch, %1
  %8 = phi i64 [ %87, %aivscope.latch ], [ 0, %1 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %88

10:                                               ; preds = %7
  %11 = getelementptr float, ptr addrspace(6) %2, i64 0
  %12 = getelementptr float, ptr addrspace(6) %3, i64 0
  %13 = getelementptr float, ptr addrspace(6) %4, i64 0
  %14 = getelementptr float, ptr addrspace(6) %5, i64 448
  %15 = getelementptr bfloat, ptr addrspace(6) %0, i64 448
  %16 = getelementptr bfloat, ptr addrspace(6) %6, i64 0
  %17 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %18 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %19 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %20

20:                                               ; preds = %61, %10
  %21 = phi i16 [ %85, %61 ], [ 0, %10 ]
  %22 = phi ptr addrspace(6) [ %33, %61 ], [ %11, %10 ]
  %23 = phi ptr addrspace(6) [ %36, %61 ], [ %12, %10 ]
  %24 = phi ptr addrspace(6) [ %39, %61 ], [ %13, %10 ]
  %25 = phi ptr addrspace(6) [ %64, %61 ], [ %14, %10 ]
  %26 = phi ptr addrspace(6) [ %84, %61 ], [ %15, %10 ]
  %27 = icmp slt i16 %21, 6
  br i1 %27, label %28, label %86

28:                                               ; preds = %20
  %29 = sext i16 %21 to i64
  %30 = mul i64 %29, 512
  %31 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %22, i32 256, i32 0, i32 1)
  %32 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 0
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 1
  %34 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %23, i32 128, i32 0, i32 1)
  %35 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 0
  %36 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 1
  %37 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %24, i32 128, i32 0, i32 1)
  %38 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 0
  %39 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 1
  br label %40

40:                                               ; preds = %44, %28
  %41 = phi i16 [ %60, %44 ], [ 0, %28 ]
  %42 = phi ptr addrspace(6) [ %53, %44 ], [ %16, %28 ]
  %43 = icmp slt i16 %41, 7
  br i1 %43, label %44, label %61

44:                                               ; preds = %40
  %45 = sext i16 %41 to i64
  %46 = mul i64 %45, 64
  %47 = add i64 %30, %46
  %48 = mul i64 %47, 4
  %49 = getelementptr i8, ptr addrspace(6) %5, i64 %48
  %50 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %49, i32 0, i32 0, i32 0)
  %51 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %42, i32 128, i32 14, i32 1)
  %52 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %51, 0
  %53 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %51, 1
  %54 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %52, <256 x i1> %19, i32 0)
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %32, <256 x i1> %17)
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %55, <64 x float> %54, <256 x i1> %17)
  %57 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %56, <256 x i1> %17, i32 0, i32 0, i32 0)
  %58 = mul i64 %47, 2
  %59 = getelementptr i8, ptr addrspace(6) %0, i64 %58
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %57, ptr addrspace(6) %59, i32 0, i32 7, i32 0, <256 x i1> %17)
  %60 = add i16 %41, 1
  br label %40

61:                                               ; preds = %40
  %62 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 2048, i32 0, i32 1)
  %63 = extractvalue { <64 x float>, ptr addrspace(6) } %62, 0
  %64 = extractvalue { <64 x float>, ptr addrspace(6) } %62, 1
  %65 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %6, i32 896, i32 14, i32 0)
  %66 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %65, <256 x i1> %19, i32 0)
  %67 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %63, <64 x float> %32, <256 x i1> %17)
  %68 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %67, <64 x float> %66, <256 x i1> %17)
  %69 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %68, <256 x i1> %17, i32 0, i32 0, i32 0)
  %70 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %69, <256 x i1> %19, i32 0)
  %71 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %70, <64 x float> %70)
  %72 = extractvalue { <64 x float>, <64 x float> } %71, 0
  %73 = extractvalue { <64 x float>, <64 x float> } %71, 1
  %74 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %72, <64 x float> %35, <256 x i1> %18)
  %75 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %72, <64 x float> %38, <256 x i1> %18)
  %76 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %73, <64 x float> %38, <256 x i1> %18)
  %77 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %73, <64 x float> %35, <256 x i1> %18)
  %78 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %74, <64 x float> %76, <256 x i1> %18)
  %79 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %75, <64 x float> %77, <256 x i1> %18)
  %80 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %78, <64 x float> %79)
  %81 = extractvalue { <64 x float>, <64 x float> } %80, 0
  %82 = extractvalue { <64 x float>, <64 x float> } %80, 1
  %83 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %81, <256 x i1> %17, i32 0, i32 0, i32 0)
  %84 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %83, ptr addrspace(6) %26, i32 1024, i32 7, i32 1, <256 x i1> %17)
  %85 = add i16 %21, 1
  br label %20

86:                                               ; preds = %20
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %86
  %87 = add i64 %8, 1
  br label %7, !llvm.loop !1

88:                                               ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
